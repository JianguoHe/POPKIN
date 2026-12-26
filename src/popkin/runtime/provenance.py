"""Write portable records of the actual inputs and software used by a run."""

from dataclasses import fields, is_dataclass
from importlib import metadata
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile


def _json_value(value):
    if callable(value):
        module = getattr(value, "__module__", type(value).__module__)
        name = getattr(value, "__qualname__", type(value).__qualname__)
        return {"callable": f"{module}.{name}"}
    if is_dataclass(value):
        return {f.name: _json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        # In particular, preserve the two endpoints of Galactic age-window keys.
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value) if math.isfinite(value) else str(value)
    return value


def write_json(path, data):
    """Replace the snapshot only after serialization succeeds."""
    payload = json.dumps(_json_value(data), indent=2, ensure_ascii=False, allow_nan=False)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(payload + "\n")
        tmp.close()
        Path(tmp.name).replace(path)


def _revision():
    # A wheel may be installed inside an unrelated repository.
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists() or not (root / "src/popkin").is_dir():
        return None

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, check=True, timeout=3,
                              capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--", "src/popkin"))}
    except (OSError, subprocess.SubprocessError):
        return None


def software():
    from popkin import __version__

    versions = {}
    for package in ("numpy", "scipy", "pandas", "numba", "llvmlite", "tqdm", "pyarrow",
                    "tables", "galpy", "agama", "astropy", "legwork"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    thread_env = {key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    return {"popkin": __version__, "python": platform.python_version(), "thread_env": thread_env,
            "platform": platform.platform(), "git": _revision(), "dependencies": versions}
