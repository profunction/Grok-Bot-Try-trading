# Kronos attribution

The Python package under `third_party/kronos/model/` is vendored from the
[Kronos](https://github.com/shiyu-coder/Kronos) repository by Yu Shi and
collaborators (Tsinghua University), commit history on the `master` branch as
fetched for this project.

- License: MIT. The full text is in `third_party/kronos/LICENSE`.
- Copyright: Copyright (c) 2025 ShiYu.
- Paper: Yu Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang,
  Jian Li. *Kronos: A Foundation Model for the Language of Financial Markets.*
  arXiv:2508.02739. https://arxiv.org/abs/2508.02739
- Weights (not vendored; downloaded at runtime from the Hugging Face Hub):
  - https://huggingface.co/NeoQuasar/Kronos-small
  - https://huggingface.co/NeoQuasar/Kronos-base
  - https://huggingface.co/NeoQuasar/Kronos-mini
  - https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base
  - https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k

`model/module.py` and `model/__init__.py` are unmodified copies.
`model/kronos.py` has two local adaptations:

1. `from .module import *` replaces the upstream `sys.path` hack so the code
   imports as a package.
2. `auto_regressive_inference(..., return_samples=False)` and
   `KronosPredictor.predict_paths(...)`. Upstream `predict` still averages
   every sample into one OHLCV path. `predict_paths` returns each path so this
   tool can report a median and a quantile band. The sampling loop itself is
   unchanged.
