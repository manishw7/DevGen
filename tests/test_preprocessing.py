"""Preprocessing tests: geometry must be preserved, never stretched."""

import numpy as np

from backend.preprocessing import crop_to_foreground, normalize_for_model


def test_normalize_returns_square_canvas_with_white_padding():
    tall = np.full((400, 100, 3), 255, dtype=np.uint8)
    tall[150:250, 20:80] = 0
    out = normalize_for_model(tall, target_height=384, target_width=384)
    assert out.shape == (384, 384, 3)
    # Corners stay white: the content is centred, not stretched.
    assert (out[0, 0] == 255).all()
    assert (out[-1, -1] == 255).all()


def test_crop_to_foreground_trims_empty_margin():
    canvas = np.full((300, 300, 3), 255, dtype=np.uint8)
    canvas[120:180, 140:200] = 0
    out = crop_to_foreground(canvas)
    assert out.shape[0] < 300
    assert out.shape[1] < 300
    assert (out == 0).any()


def test_crop_of_blank_image_is_unchanged():
    blank = np.full((80, 80, 3), 255, dtype=np.uint8)
    out = crop_to_foreground(blank)
    assert out.shape == (80, 80, 3)
