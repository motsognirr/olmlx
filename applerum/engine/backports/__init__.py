"""mlx-lm architectures backported to the pinned mlx-lm release line.

applerum pins mlx-lm below the next minor (#468), so architectures that land
upstream after the pinned release are vendored here and registered under
their upstream module name (``mlx_lm.models.<model_type>``). That keeps
mlx-lm's own ``_get_classes`` lookup and applerum's ``_detect_model_kind``
``find_spec`` probe working unchanged. A module mlx-lm already ships always
wins, so a pin bump retires the backport without code changes.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys

logger = logging.getLogger(__name__)

# upstream model_type -> vendored module
_BACKPORTS = {
    "flint": "applerum.engine.backports.flint",
    "gigachat4": "applerum.engine.backports.gigachat4",
}

_installed = False
_warned: set[str] = set()  # warn once per architecture; retries log at debug


def install_mlx_lm_backports() -> None:
    """Register vendored architectures that the installed mlx-lm lacks. Idempotent.

    A backport that fails to import (any exception, e.g. mlx/mlx-lm drift) is logged and left
    unregistered rather than raised, so it only affects loading that
    architecture; the call is retried on the next load until it succeeds.
    """
    global _installed
    if _installed:
        return
    ok = True
    for model_type, module_name in _BACKPORTS.items():
        target = f"mlx_lm.models.{model_type}"
        try:
            if target in sys.modules or importlib.util.find_spec(target) is not None:
                continue
            module = importlib.import_module(module_name)
            sys.modules[target] = module
            # Also bind it on the package, so `from mlx_lm.models import flint`
            # and attribute access behave like a real submodule.
            setattr(importlib.import_module("mlx_lm.models"), model_type, module)
            logger.debug("Registered backported mlx-lm architecture %r", model_type)
        except Exception as exc:  # any drift must only cost this architecture
            ok = False
            log = logger.debug if model_type in _warned else logger.warning
            _warned.add(model_type)
            log("Backported mlx-lm architecture %r not registered: %s", model_type, exc)
    _installed = ok
