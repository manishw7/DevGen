"""NER extraction tests, including a regression for the Devanagari boundary bug.

`\\b` does not match after a Devanagari word that ends in a combining mark
(anusvara, matra), so "काठमाडौं" used to be silently dropped from districts.
"""

from backend.ner_extractor import extract_entities, summarize_entities


def test_devanagari_district_with_trailing_anusvara_is_found():
    entities = extract_entities("काठमाडौं जिल्ला, प्रदेश ३")
    assert "काठमाडौं" in entities["districts"]


def test_latin_district_names_still_match():
    entities = extract_entities("Lalitpur district, near Kathmandu")
    assert set(entities["districts"]) == {"Lalitpur", "Kathmandu"}


def test_devanagari_date_is_extracted():
    entities = extract_entities("मिति २०७८/०३/१५ मा जारी")
    assert "२०७८/०३/१५" in entities["dates"]


def test_ascii_date_is_extracted():
    entities = extract_entities("issued on 2078-03-15")
    assert "2078-03-15" in entities["dates"]


def test_citizenship_number_is_extracted():
    entities = extract_entities("नागरिकता नं 12-34-56-78901")
    assert "12-34-56-78901" in entities["citizenship_numbers"]


def test_killa_and_paana_numbers_are_extracted():
    entities = extract_entities("कित्ता नं. १२३, पाना नं. ४५")
    assert "१२३" in entities["killa_numbers"]
    assert "४५" in entities["paana_numbers"]


def test_ward_and_province_are_extracted():
    entities = extract_entities("प्रदेश ३, वडा नं १०")
    assert "३" in entities["provinces"]
    assert "१०" in entities["wards"]


def test_summary_mentions_found_fields():
    summary = summarize_entities(extract_entities("काठमाडौं, मिति २०७८/०३/१५"))
    assert "काठमाडौं" in summary
    assert "२०७८/०३/१५" in summary


def test_empty_text_is_safe():
    entities = extract_entities("")
    assert entities["_field_count"] == 0
    assert summarize_entities(entities) == "No structured entities found."
