"""Stream MAT v5 files and extract sentence -> sum(word TRT) without loading large arrays.

ZuCo results mats embed raw EEG as top-level (often zlib-compressed) variables,
so scipy.io.loadmat can exceed memory limits on constrained machines. This reader
walks the v5 structure and parses only the `sentenceData` member.
"""
from __future__ import annotations

import glob
import math
import pickle
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

MI_MATRIX = 14
MI_COMPRESSED = 15
MX_STRUCT = 2
MX_CHAR = 4
MX_DOUBLE = 6


class FileStream:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        return self.f.read(n)

    def skip(self, n):
        if n > 0:
            self.f.seek(n, 1)

    def tell(self):
        return self.f.tell()

    def seek(self, pos):
        self.f.seek(pos)


class ZStream:
    """Forward-only view of one zlib-compressed member inside the file."""

    def __init__(self, f, nbytes):
        self.f = f
        self.remaining = nbytes
        self.z = zlib.decompressobj()
        self.buf = bytearray()
        self.off = 0
        self.pos = 0
        self.done = False

    def _fill(self, k):
        while len(self.buf) - self.off < k and not self.done:
            if self.remaining > 0:
                chunk = self.f.read(min(1 << 22, self.remaining))
                if not chunk:
                    self.remaining = 0
                    continue
                self.remaining -= len(chunk)
                self.buf += self.z.decompress(chunk)
            else:
                tail = self.z.flush()
                self.done = True
                if tail:
                    self.buf += tail
        if self.off > (1 << 20):
            del self.buf[:self.off]
            self.off = 0

    def read(self, n):
        self._fill(n)
        out = bytes(self.buf[self.off:self.off + n])
        self.off += len(out)
        self.pos += len(out)
        return out

    def skip(self, n):
        while n > 0:
            step = min(n, 1 << 20)
            self.read(step)
            n -= step

    def tell(self):
        return self.pos


class Reader:
    def __init__(self, path):
        self.file = open(path, "rb", buffering=1 << 20)
        self.file.seek(126)
        marker = self.file.read(2)
        self.e = "<" if marker == b"IM" else ">"
        self.s = FileStream(self.file)

    def close(self):
        self.file.close()

    def tag(self):
        """Read an 8-byte tag; stream is left at the data start."""
        b = self.s.read(8)
        if len(b) < 8:
            return None
        w0, w1 = struct.unpack(self.e + "II", b)
        if w0 >> 16:
            n = w0 >> 16
            return ("small", w0 & 0xFFFF, b[4:4 + n], n)
        return ("full", w0, w1, w1)

    def read(self, n):
        data = self.s.read(n)
        pad = (-n) % 8
        if pad:
            self.s.skip(pad)
        return data

    def skip(self, n):
        self.s.skip(n + (-n) % 8)

    def skip_to(self, pos):
        if pos < self.s.tell():
            raise ValueError(f"backward skip {self.s.tell()} -> {pos}")
        self.s.skip(pos - self.s.tell())


def read_element(r: Reader):
    kind, typ, payload, n = r.tag()
    if kind == "small":
        return typ, payload
    return typ, r.read(n)


def skip_element(r: Reader):
    kind, typ, payload, n = r.tag()
    if kind == "full":
        r.s.skip(n + (-n) % 8)


def matrix_header(r: Reader, tag=None):
    kind, typ, payload, n = tag if tag is not None else r.tag()
    if kind != "full" or typ != MI_MATRIX:
        raise ValueError(f"expected miMATRIX, got {typ}")
    end = r.s.tell() + n
    typ, flags_data = read_element(r)
    if typ != 6:
        raise ValueError(f"bad flags type {typ}")
    mclass = struct.unpack(r.e + "I", flags_data[:4])[0] & 0xFF
    typ, dims_data = read_element(r)
    if typ != 5:
        raise ValueError(f"bad dims type {typ}")
    nd = len(dims_data) // 4
    dims = struct.unpack(r.e + f"{nd}i", dims_data)
    typ, name_data = read_element(r)
    name = name_data.split(b"\x00")[0].decode("latin1")
    return mclass, dims, name, end


def struct_fields(r: Reader):
    typ, data = read_element(r)
    if typ != 5:
        raise ValueError(f"bad field-name-length type {typ}")
    flen = struct.unpack(r.e + "i", data[:4])[0]
    typ, blob = read_element(r)
    nf = len(blob) // flen
    return [blob[i * flen:(i + 1) * flen].split(b"\x00")[0].decode("latin1")
            for i in range(nf)]


def parse_string(r: Reader):
    mclass, dims, name, end = matrix_header(r)
    if mclass != MX_CHAR:
        raise ValueError(f"expected char, got class {mclass}")
    typ, data = read_element(r)
    if typ in (4, 17):
        text = data.decode("utf-16-le" if r.e == "<" else "utf-16-be", "replace")
    elif typ == 16:
        text = data.decode("utf-8", "replace")
    elif typ == 18:
        text = data.decode("utf-32-le" if r.e == "<" else "utf-32-be", "replace")
    else:
        text = data.decode("latin1", "replace")
    r.skip_to(end)
    return text.rstrip("\x00")


DTYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4",
          7: "f4", 9: "f8", 12: "i8", 13: "u8"}


def parse_scalar_double(r: Reader):
    mclass, dims, name, end = matrix_header(r)
    if mclass not in (MX_DOUBLE, 7):
        r.skip_to(end)
        return float("nan")
    typ, data = read_element(r)
    code = DTYPES.get(typ)
    if code is None or len(data) < np.dtype(code).itemsize:
        r.skip_to(end)
        return float("nan")
    value = float(np.frombuffer(data, dtype=r.e + code, count=1)[0])
    r.skip_to(end)
    return value


def parse_words(r: Reader) -> float:
    mclass, dims, name, end = matrix_header(r)
    if mclass != MX_STRUCT:
        r.skip_to(end)
        return float("nan")
    fields = struct_fields(r)
    total = 0.0
    seen = False
    for _ in range(int(dims[0]) * (int(dims[1]) if len(dims) > 1 else 1)):
        for fld in fields:
            if fld == "TRT":
                value = parse_scalar_double(r)
                if math.isfinite(value):
                    total += value
                    seen = True
            else:
                skip_element(r)
    r.skip_to(end)
    return total if seen else float("nan")


def parse_sentence_data(r: Reader, header=None):
    mclass, dims, name, end = header if header else matrix_header(r)
    if mclass != MX_STRUCT:
        raise ValueError(f"sentenceData is class {mclass}, not struct")
    fields = struct_fields(r)
    out = {}
    for _ in range(int(dims[0]) * (int(dims[1]) if len(dims) > 1 else 1)):
        content = None
        total = float("nan")
        for fld in fields:
            if fld == "content":
                content = parse_string(r)
            elif fld == "word":
                total = parse_words(r)
            else:
                skip_element(r)
        if content:
            out[content.strip()] = total
    r.skip_to(end)
    return out


def extract(path):
    r = Reader(path)
    try:
        r.s.seek(128)
        while True:
            tag = r.tag()
            if tag is None:
                raise ValueError("sentenceData not found")
            kind, typ, payload, n = tag
            if kind == "small":
                continue
            if typ == MI_MATRIX:
                mclass, dims, name, end = matrix_header(r)
                if name == "sentenceData":
                    return parse_sentence_data(r, (mclass, dims, name, end))
                r.skip_to(end)
            elif typ == MI_COMPRESSED:
                start = r.s.tell()
                outer = r.s
                inner = ZStream(r.file, n)
                r.s = inner
                itag = r.tag()
                found = False
                if itag is not None and itag[0] == "full" and itag[1] == MI_MATRIX:
                    mclass, dims, name, iend = matrix_header(r, itag)
                    if name == "sentenceData":
                        found = True
                if found:
                    return parse_sentence_data(r, (mclass, dims, name, iend))
                r.s = outer
                r.s.seek(start + n)
            else:
                r.skip(n)
    finally:
        r.close()


def main():
    files = sorted(glob.glob("data/raw/ZuCo/*/Matlab_files/*.mat"))
    if not files:
        raise SystemExit("no raw ZuCo mats under data/raw/ZuCo")
    out = {}
    for path in files:
        subject = re.search(r"results([A-Z0-9]+)_", Path(path).name).group(1)
        rows = extract(path)
        out.setdefault(subject, {}).update(rows)
        print(f"{subject} {Path(path).name}: {len(rows)} sentences", flush=True)
    Path("data/reading_times.pkl").write_bytes(pickle.dumps(out))
    print(f"wrote data/reading_times.pkl "
          f"({sum(len(v) for v in out.values())} entries)", flush=True)


if __name__ == "__main__":
    main()
