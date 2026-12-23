"""CER metric tests. Importing the engine pulls in torch/transformers, so this
file is slower than the others but still runs without any model weights."""

from backend.trocr_engine import CERCalculator


def test_identical_strings_score_zero():
    result = CERCalculator.calculate("नमस्ते", "नमस्ते")
    assert result["cer"] == 0.0
    assert result["edit_distance"] == 0


def test_one_substitution_over_six_characters():
    result = CERCalculator.calculate("नमस्तो", "नमस्ते")
    assert result["edit_distance"] == 1
    assert round(result["cer"], 4) == round(1 / 6, 4)


def test_empty_prediction_scores_one():
    result = CERCalculator.calculate("", "नमस्ते")
    assert result["cer"] == 1.0


def test_lengths_are_reported():
    result = CERCalculator.calculate("नमस", "नमस्ते")
    assert result["prediction_length"] == 3
    assert result["reference_length"] == 6
