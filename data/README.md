# Data

This directory contains **derived metadata only**. Raw EEG recordings are not
redistributed.

- `manifests/zuco-nr-tsr-folds.json`: six subject- and text-disjoint ZuCo 1.0
  folds. Each fold has train/validation/test pair lists, test-subject support
  pairs, and verification statistics (BSLR = TSLR = 0).
- `manifests/zuco2bp18-folds.json`: six folds over the 18 ZuCo 2.0 readers.
- `zuco2_sentences.txt`: the 333 unique ZuCo 2.0 sentences used only as
  external distractors in the bank stress test. Test references are removed
  before scoring.
- `ext_brown2k.txt`: 2,000 sentences from the Brown corpus, used as an external
  candidate inventory. Test references are removed before scoring.
- `scrambled_bank2k.txt`: 2,000 synthetic sentences sampled from the ZuCo 1.0
  training unigram distribution with lengths matched to the training bank;
  used for the random-bank control.

ZuCo 1.0 and ZuCo 2.0 are available from OSF under their original licenses:

- ZuCo 1.0: <https://osf.io/q3zws/>
- ZuCo 2.0: <https://osf.io/2urht/>

The download and conversion commands are in the top-level README.
