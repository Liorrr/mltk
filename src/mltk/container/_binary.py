"""Discovery of the Trivy binary on the host.

The ``mltk.container`` module shells out to Trivy for vulnerability
scanning. This helper locates the binary in order: the ``TRIVY_BIN``
environment variable (explicit override), the system
``PATH`` (covers manual installs and package managers),
the ``trivy-py`` Python package (which bundles a binary under
``site-packages/trivy/bin/``), and finally raises an ``ImportError``
with a clear install hint when none is found.

Keeping discovery in one place means every call site fails with the
same actionable message instead of cryptic subprocess errors.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

__all__ = ["find_trivy_binary"]


def find_trivy_binary() -> str:
    """Return the path to an available Trivy binary.

    Resolution order: the ``TRIVY_BIN`` environment variable (an empty
    value counts as unset), then ``PATH``, then the ``trivy-py`` package.

    Returns:
        Filesystem path to the Trivy executable.

    Raises:
        ImportError: If ``TRIVY_BIN`` is set but does not point at an
            existing file (there is no fallback in that case), or if no
            Trivy binary can be located on ``PATH`` or inside an
            installed ``trivy-py`` package.
    """
    override = os.environ.get("TRIVY_BIN", "").strip()
    if override:
        if Path(override).is_file():
            return override
        raise ImportError(
            f"TRIVY_BIN is set to '{override}', but that path does not exist "
            "or is not a file. Point TRIVY_BIN at the full path of a Trivy "
            "executable, or "
            "unset it to auto-detect Trivy on PATH or in trivy-py."
        )

    found = shutil.which("trivy")
    if found:
        return found

    try:
        import trivy as trivy_py  # noqa: PLC0415
    except ImportError:
        trivy_py = None

    if trivy_py is not None and getattr(trivy_py, "__file__", None):
        bin_dir = Path(trivy_py.__file__).parent / "bin"
        for candidate in ("trivy", "trivy.exe"):
            bin_path = bin_dir / candidate
            if bin_path.exists():
                return str(bin_path)

    raise ImportError(
        "Trivy binary not found. Install via: pip install mlspec[container] "
        "or install Trivy separately: "
        "https://trivy.dev/latest/getting-started/installation/"
    )
