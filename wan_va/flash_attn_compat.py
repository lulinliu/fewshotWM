from __future__ import annotations

import sys
import tempfile
from pathlib import Path


def install_flash_attn_stub() -> Path:
    stub_root = Path(tempfile.mkdtemp(prefix="wanva_flash_attn_stub_"))
    stub_pkg = stub_root / "flash_attn"
    stub_pkg.mkdir(parents=True, exist_ok=True)
    (stub_pkg / "__init__.py").write_text(
        "flash_attn_func = None\nflash_attn_varlen_func = None\n",
        encoding="utf-8",
    )
    (stub_pkg / "flash_attn_interface.py").write_text(
        "_wrapped_flash_attn_backward = None\n"
        "_wrapped_flash_attn_forward = None\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(stub_root))
    return stub_root


def install_flash_attn_stub_if_needed() -> Path | None:
    try:
        import flash_attn  # noqa: F401
    except Exception:
        return install_flash_attn_stub()
    return None
