from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import torch


class TextEmbedder:
    """Frozen sentence encoder used to build OT prototypes."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        cache_path: str | Path | None = None,
        batch_size: int = 64,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.batch_size = batch_size
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, np.ndarray] = {}
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, "rb") as handle:
                self.cache = pickle.load(handle)

    @torch.no_grad()
    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(self.device)
        hidden = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        return torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()

    def encode(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for start in range(0, len(missing), self.batch_size):
            chunk = missing[start : start + self.batch_size]
            vectors = self._encode_batch(chunk)
            for text, vector in zip(chunk, vectors):
                self.cache[text] = vector.astype(np.float32)
        if missing and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "wb") as handle:
                pickle.dump(self.cache, handle)
        return np.stack([self.cache[t] for t in texts])

    @property
    def dim(self) -> int:
        if self.cache:
            return int(next(iter(self.cache.values())).shape[0])
        return int(self.model.config.hidden_size)


class ContextualWordEmbedder:
    """Per-word contextual vectors from a sentence encoder.

    Each word occurrence is represented by the mean of its subword token states
    in the sentence, so the same word receives different targets in different
    contexts.
    """

    WORD = re.compile(r"[a-z0-9']+", re.I)

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        cache_path: str | Path | None = None,
        batch_size: int = 32,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.batch_size = batch_size
        self.dim = int(self.model.config.hidden_size)
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, np.ndarray] = {}
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, "rb") as handle:
                self.cache = pickle.load(handle)

    @torch.no_grad()
    def _encode_batch(self, texts: list[str]) -> list[np.ndarray]:
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=128,
            return_tensors="pt", return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping").tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        hidden = self.model(**enc).last_hidden_state
        out = []
        for b, text in enumerate(texts):
            vecs = []
            for match in self.WORD.finditer(text):
                start, end = match.span()
                ids = [i for i, (a, z) in enumerate(offsets[b])
                       if z > start and a < end]
                if not ids:
                    ids = [i for i, (a, z) in enumerate(offsets[b]) if z > a]
                if not ids:
                    vecs.append(np.zeros(self.dim, dtype=np.float32))
                    continue
                vec = hidden[b, ids].mean(dim=0)
                vec = torch.nn.functional.normalize(vec, dim=0)
                vecs.append(vec.cpu().numpy().astype(np.float32))
            out.append(np.stack(vecs) if vecs
                       else np.zeros((0, self.dim), dtype=np.float32))
        return out

    def encode(self, texts: list[str]) -> list[np.ndarray]:
        """Return one (n_words, dim) array per input text."""
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for start in range(0, len(missing), self.batch_size):
            chunk = missing[start:start + self.batch_size]
            for text, vecs in zip(chunk, self._encode_batch(chunk)):
                self.cache[text] = vecs
        if missing and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "wb") as handle:
                pickle.dump(self.cache, handle)
        return [self.cache[t] for t in texts]
