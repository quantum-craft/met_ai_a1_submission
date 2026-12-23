"""Load just the compatible Mesh64 extension, without adding a second NumPy to Kit."""
from importlib import import_module, util, machinery
from pathlib import Path
import sys


def load_backend(root):
    try:
        md = import_module("manifold3d")
    except ModuleNotFoundError as exc:
        if exc.name != "manifold3d":
            raise
        site = Path(root) / ".venv" / "Lib" / "site-packages"
        path = next((site / ("manifold3d" + suffix) for suffix in machinery.EXTENSION_SUFFIXES
                     if (site / ("manifold3d" + suffix)).is_file()), None)
        if path is None:
            raise ImportError("Install requirements.txt in the project .venv with matching Python.")
        spec = util.spec_from_file_location("manifold3d", path)
        md = util.module_from_spec(spec)
        spec.loader.exec_module(md)
    if (not hasattr(md, "Mesh64") or not hasattr(md, "Manifold")
            or (md.Manifold.cube() ^ md.Manifold.cube()).volume() != 1.):
        raise ImportError("The Mesh64 Boolean backend failed its unit cube check.")
    sys.modules["manifold3d"] = md
    return md
