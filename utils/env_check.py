"""Preflight checks for FreeOrbit4D runtime dependencies."""

from __future__ import annotations

import os
import sys
from typing import Iterable, List


# Core deps expected from the freeorbit4d conda env (setup_env.sh).
CONDA_CORE_MODULES = (
    'open3d',
    'trimesh',
    'splines',
    'pytorch3d',
)

# Optional deps installed to .vendor_py via scripts/install_vendor_deps.sh.
VENDOR_MODULES = (
    'smplx',
    'ultralytics',
    'json_tricks',
)


def _missing_modules(modules: Iterable[str]) -> List[str]:
    missing = []
    for name in modules:
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    return missing


def require_freeorbit4d_deps(stage: str | None = None) -> None:
    """Exit with a helpful message if required modules are unavailable."""
    # Ensure .vendor_py is on sys.path before checking vendor-only packages.
    try:
        from utils.vendor_path import ensure_vendor_path
        ensure_vendor_path()
    except Exception:
        pass

    missing_core = _missing_modules(CONDA_CORE_MODULES)
    missing_vendor = _missing_modules(VENDOR_MODULES)

    if not missing_core and not missing_vendor:
        return

    lines = ['FreeOrbit4D dependency check failed.', '']

    if missing_core:
        lines.append(f'Missing core packages: {", ".join(missing_core)}')
        lines.append('')
        lines.append('You are likely on the shared pytorch module env (base), which is read-only.')
        lines.append('Activate the project conda env first:')
        lines.append('  conda activate /projects/bbug/ht28/conda_envs/freeorbit4d')
        lines.append('  # or: conda activate freeorbit4d')
        lines.append('')
        lines.append('If that env does not exist yet:')
        lines.append('  bash setup_env.sh')

    if missing_vendor:
        lines.append(f'Missing vendor packages: {", ".join(missing_vendor)}')
        lines.append('')
        lines.append('Install SMPL-X / rembg packages into the project vendor dir:')
        lines.append('  bash scripts/install_vendor_deps.sh')
        lines.append('')
        lines.append('Do NOT use plain pip install on the shared module env — it will fail with')
        lines.append('Permission denied (read-only site-packages).')

    lines.append('')
    lines.append(f'Current python: {sys.executable}')
    lines.append(f'PYTHONNOUSERSITE={os.environ.get("PYTHONNOUSERSITE", "unset")}')

    print('\n'.join(lines), file=sys.stderr)
    sys.exit(1)
