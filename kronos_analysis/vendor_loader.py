"""Load the vendored Kronos package without installing it separately."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace


@lru_cache(maxsize=1)
def load_kronos_modules():
    """Import vendored ``Kronos``, ``KronosTokenizer``, and ``KronosPredictor``."""
    vendor_root = Path(__file__).resolve().parents[1] / "third_party" / "kronos"
    vendor_str = str(vendor_root)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)

    from model import Kronos, KronosPredictor, KronosTokenizer
    from model.kronos import auto_regressive_inference

    return SimpleNamespace(
        Kronos=Kronos,
        KronosTokenizer=KronosTokenizer,
        KronosPredictor=KronosPredictor,
        auto_regressive_inference=auto_regressive_inference,
        vendor_root=vendor_root,
    )
