"""Bootstrap project-local Python packages installed under .vendor_py."""

from __future__ import annotations

import sys
from pathlib import Path

_VENDOR_DIRNAME = '.vendor_py'
_bootstrapped = False


def ensure_vendor_path(project_root: Path | None = None) -> Path | None:
    """Append .vendor_py to sys.path if it exists (HPC-friendly installs).

    Appended (not prepended) so the active conda env keeps precedence for packages
    like rembg/open3d, while .vendor_py fills gaps such as smplx/ultralytics.
    """
    global _bootstrapped
    if _bootstrapped:
        root = project_root or Path(__file__).resolve().parent.parent
        vendor_dir = root / _VENDOR_DIRNAME
        return vendor_dir if vendor_dir.is_dir() else None

    root = project_root or Path(__file__).resolve().parent.parent
    vendor_dir = root / _VENDOR_DIRNAME
    _bootstrapped = True

    if vendor_dir.is_dir():
        vendor_str = str(vendor_dir)
        if vendor_str not in sys.path:
            sys.path.append(vendor_str)

    return vendor_dir if vendor_dir.is_dir() else None
