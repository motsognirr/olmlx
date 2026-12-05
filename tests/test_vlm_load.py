"""Conformance test for the mlx-vlm load chokepoint.

All ``mlx_vlm.load`` calls must go through ``applerum.engine.vlm_load.load_vlm``
so load-time hooks (engine/qwen4_exp_ple.py's external PLE view) are applied
structurally — a call site that bypasses the chokepoint silently loses them.
"""

import re
from pathlib import Path

APPLERUM_ROOT = Path(__file__).resolve().parents[1] / "applerum"


def test_no_direct_mlx_vlm_load_call_sites():
    offenders = []
    for path in APPLERUM_ROOT.rglob("*.py"):
        if path.name == "vlm_load.py":
            continue
        text = path.read_text()
        for i, line in enumerate(text.splitlines(), start=1):
            if re.search(r"\bmlx_vlm\s*\.\s*load\s*\(", line):
                offenders.append(f"{path.relative_to(APPLERUM_ROOT.parent)}:{i}")
    assert not offenders, (
        "Direct mlx_vlm.load call sites found — route them through "
        "applerum.engine.vlm_load.load_vlm so load-time workarounds apply: "
        + ", ".join(offenders)
    )
