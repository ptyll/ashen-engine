"""Light along real paths on Linux: OpenGL draws what is seen, Vulkan follows the light from there.

SlangPy is optional. Without it, or on a card without ray queries, `availability()` says why and the
renderer keeps drawing as before. Install it apart from the engine and name its site-packages folder
in ASHEN_PATHS_LIB, or install it into the engine's own environment.
"""
import importlib
import importlib.util
import os
from pathlib import Path
import sys

LIBRARY = "ASHEN_PATHS_LIB"
_device = None


def _slangpy():
    folder = os.environ.get(LIBRARY)
    if folder and folder not in sys.path:
        if not Path(folder, "slangpy").is_dir():
            raise RuntimeError(f"{LIBRARY}={folder} holds no SlangPy.")
        # Appended last, so the engine keeps its own NumPy.
        sys.path.append(folder)
    try:
        return importlib.import_module("slangpy")
    except ImportError as exc:
        raise RuntimeError(f"SlangPy is not installed ({exc}). Install slangpy 0.43.1 and set {LIBRARY} "
                           "to its site-packages folder.") from None


def installed():
    """Whether SlangPy can be found, without loading it or touching the card."""
    folder = os.environ.get(LIBRARY)
    if folder:
        return Path(folder, "slangpy").is_dir()
    return importlib.util.find_spec("slangpy") is not None


def device():
    """One Vulkan device for the process. Raises RuntimeError with the reason it cannot be made."""
    global _device
    if _device is None:
        spy = _slangpy()
        try:
            made = spy.Device(type=spy.DeviceType.vulkan, enable_hot_reload=False, label="ashen-paths")
        except Exception as exc:
            raise RuntimeError(f"No Vulkan device for ray tracing: {exc}") from None
        missing = [name for name in ("acceleration_structure", "ray_query")
                   if not made.has_feature(getattr(spy.Feature, name))]
        if missing:
            name = made.info.adapter_name
            made.close()
            raise RuntimeError(f"{name} has no {', '.join(missing)}, so it cannot follow light along paths.")
        _device = made
    return spy_module(), _device


def spy_module():
    return sys.modules["slangpy"]


def availability():
    """(True, device name) or (False, why not)."""
    try:
        _, made = device()
    except RuntimeError as exc:
        return False, str(exc)
    return True, made.info.adapter_name
