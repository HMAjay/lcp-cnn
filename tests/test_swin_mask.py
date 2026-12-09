"""Swin window masking: opt-in masked windows vs. paper-compatible default."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

from pulmoscan.classification.model import build_model  # noqa: E402
from pulmoscan.classification.swin3d import _window_attention_mask  # noqa: E402


def test_mask_blocks_padding_keys():
    mask = _window_attention_mask((3, 3, 3), (4, 4, 4), (2, 2, 2), (0, 0, 0), torch.device("cpu"))
    assert mask is not None and mask.shape == (8, 8, 8)
    # Window 0 covers indices 0..1 on every axis: all real tokens, no masking.
    assert torch.all(mask[0] == 0)
    # Last window covers indices 2..3: only (2,2,2) is real, 7 keys masked.
    assert int((mask[-1][0] < 0).sum()) == 7


def test_no_mask_needed_without_shift_or_padding():
    assert _window_attention_mask((4, 4, 4), (4, 4, 4), (2, 2, 2), (0, 0, 0), torch.device("cpu")) is None


def test_masked_and_default_models_share_state_dict():
    cfg = {"swin": {"masked_windows": False}}
    a = build_model(cfg).eval()
    b = build_model({"swin": {"masked_windows": True}}).eval()
    # No new parameters/buffers: the paper checkpoint loads into either mode.
    b.load_state_dict(a.state_dict())
    x = torch.rand(2, 1, 48, 48, 48)
    with torch.no_grad():
        pa, pb = a(x), b(x)
    assert pa.shape == pb.shape == (2,)
    assert torch.isfinite(pb).all()
    assert not torch.allclose(pa, pb)  # masking actually changes the computation
