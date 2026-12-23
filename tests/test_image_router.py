"""Image router tests: the pure-CV decision between character and word."""

from PIL import Image, ImageDraw

from backend.image_router import classify_input_type, _count_blobs


def _canvas(w, h):
    img = Image.new("RGB", (w, h), "white")
    return img, ImageDraw.Draw(img)


def test_single_compact_glyph_is_a_character():
    img, draw = _canvas(100, 100)
    draw.rectangle([40, 40, 60, 60], fill="black")
    result = classify_input_type(img)
    assert result["type"] == "character"
    assert result["blob_count"] == 1


def test_wide_multi_blob_strip_is_a_word():
    img, draw = _canvas(240, 60)
    for i in range(5):
        x = 20 + i * 40
        draw.rectangle([x, 20, x + 18, 40], fill="black")
    result = classify_input_type(img)
    assert result["type"] == "word"
    assert result["aspect_ratio"] > 2.5


def test_blank_image_defaults_to_character():
    img, _ = _canvas(80, 80)
    result = classify_input_type(img)
    assert result["type"] == "character"
    assert result["reason"] == "very_low_ink"


def test_blob_counter_ignores_specks():
    img, draw = _canvas(60, 60)
    draw.rectangle([10, 10, 30, 30], fill="black")
    draw.point((50, 50), fill="black")
    binary = [[1 if img.getpixel((x, y)) == (0, 0, 0) else 0 for x in range(60)] for y in range(60)]
    import numpy as np
    assert _count_blobs(np.array(binary, dtype=np.uint8), min_size=10) == 1
