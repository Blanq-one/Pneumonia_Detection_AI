"""
Tests for inference controller initialization behavior.
"""

from __future__ import annotations

import pytest

from app.controllers.inference_controller import InferenceController


def test_inference_controller_requires_checkpoint(tmp_path):
    fake_checkpoint = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError):
        InferenceController(checkpoint_path=fake_checkpoint)

