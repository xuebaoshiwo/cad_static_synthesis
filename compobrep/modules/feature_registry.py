"""Dynamic registry for accepted CompoBRep Port-Typed Feature Modules."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

FEATURES_DIR = Path(__file__).resolve().parent / "features"


def _load_module(py_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"compobrep.modules.features.{py_path.stem}", py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load feature module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_feature_modules() -> dict[str, dict[str, Any]]:
    """Discover and load all accepted feature modules from `compobrep/modules/features/`."""
    registry: dict[str, dict[str, Any]] = {}
    if not FEATURES_DIR.is_dir():
        return registry
    for path in sorted(FEATURES_DIR.glob("*.py")):
        if path.name.startswith("_"):
            continue
        mod = _load_module(path)
        meta = getattr(mod, "MODULE_META", None)
        fn = getattr(mod, "apply_feature", None)
        if not isinstance(meta, dict) or not callable(fn):
            continue
        name = str(meta.get("name") or path.stem)
        registry[name] = {
            "name": name,
            "path": str(path),
            "meta": dict(meta),
            "apply_feature": fn,
            "module": mod,
        }
    return registry


def get_feature_module(name: str) -> dict[str, Any]:
    mods = load_feature_modules()
    if name not in mods:
        raise KeyError(f"Feature module not found: {name!r} (available: {sorted(mods)})")
    return mods[name]


def list_feature_names() -> list[str]:
    return sorted(load_feature_modules().keys())


def list_features_for_port(port_type: str) -> list[dict[str, Any]]:
    return [
        entry for entry in load_feature_modules().values()
        if port_type in (entry["meta"].get("port_types") or ())
    ]
