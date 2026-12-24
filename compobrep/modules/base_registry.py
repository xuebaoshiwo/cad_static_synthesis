"""Dynamic registry for accepted CompoBRep Base Modules."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

BASES_DIR = Path(__file__).resolve().parent / "bases"


def _load_module(py_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"compobrep.modules.bases.{py_path.stem}", py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load base module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_base_modules(*, reload: bool = False) -> dict[str, dict[str, Any]]:
    """Discover and load all accepted base modules from `compobrep/modules/bases/`."""
    registry: dict[str, dict[str, Any]] = {}
    if not BASES_DIR.is_dir():
        return registry
    for path in sorted(BASES_DIR.glob("*.py")):
        if path.name.startswith("_"):
            continue
        mod = _load_module(path)
        meta = getattr(mod, "MODULE_META", None)
        fn = getattr(mod, "build_base", None)
        if not isinstance(meta, dict) or not callable(fn):
            continue
        name = str(meta.get("name") or path.stem)
        registry[name] = {
            "name": name,
            "path": str(path),
            "meta": dict(meta),
            "build_base": fn,
            "module": mod,
        }
    return registry


def get_base_module(name: str) -> dict[str, Any]:
    mods = load_base_modules()
    if name not in mods:
        raise KeyError(f"Base module not found: {name!r} (available: {sorted(mods)})")
    return mods[name]


def list_base_names() -> list[str]:
    return sorted(load_base_modules().keys())
