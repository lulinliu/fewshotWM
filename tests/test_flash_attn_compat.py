from __future__ import annotations

import sys

from wan_va.flash_attn_compat import install_flash_attn_stub


def test_install_flash_attn_stub_creates_importable_stub(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "flash_attn", raising=False)
    monkeypatch.delitem(sys.modules, "flash_attn.flash_attn_interface", raising=False)

    stub_root = install_flash_attn_stub()

    assert stub_root.exists()
    assert str(stub_root) == sys.path[0]

    import flash_attn
    from flash_attn import flash_attn_interface

    assert flash_attn.flash_attn_func is None
    assert flash_attn.flash_attn_varlen_func is None
    assert flash_attn_interface._wrapped_flash_attn_forward is None
    assert flash_attn_interface._wrapped_flash_attn_backward is None
