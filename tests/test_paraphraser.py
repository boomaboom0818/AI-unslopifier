"""Tests for hard-lock rules and end-to-end low-stakes paraphrasing."""

from __future__ import annotations

import pytest
import spacy

from lowstakes_paraphraser.config import ParaphraserConfig
from lowstakes_paraphraser.locks import compute_document_topic_nouns, evaluate_sentence_locks
from lowstakes_paraphraser.paraphraser import LowStakesParaphraser


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


@pytest.fixture(scope="module")
def paraphraser():
    return LowStakesParaphraser(ParaphraserConfig(seed=42))


def test_locks_protect_entities_negations_and_epistemics(nlp):
    text = (
        'In 2024, Albert Einstein never proved the "quantum" theory (Smith, 2020), '
        "and the weather remained cold and overcast."
    )
    doc = nlp(text)
    sent = next(doc.sents)
    locks = evaluate_sentence_locks(sent, ParaphraserConfig())
    by_word = {tok.text: locks[i] for i, tok in enumerate(sent)}

    assert by_word["2024"].locked
    assert by_word["Albert"].locked
    assert by_word["Einstein"].locked
    assert by_word["never"].locked and by_word["never"].reason == "logical_or_epistemic"
    assert by_word["proved"].locked and by_word["proved"].reason == "logical_or_epistemic"
    assert by_word["quantum"].locked and by_word["quantum"].reason == "inside_quotes"
    assert by_word["Smith"].locked
    assert not by_word["overcast"].locked
    assert not by_word["cold"].locked


def test_topic_nouns_locked_when_repeated(nlp):
    text = (
        "The algorithm runs quickly. This algorithm scales well. "
        "Finally, the algorithm avoids memory leaks."
    )
    doc = nlp(text)
    topic_nouns = compute_document_topic_nouns(doc, min_count=3)
    assert "algorithm" in topic_nouns


def test_end_to_end_paraphrase_preserves_meaning_and_ppl_band(paraphraser):
    text = (
        "The weather today was cold and overcast, making the long walk across campus "
        "feel unusually quiet. Several students hurried toward the library to finish "
        "their assignments before the evening lecture began."
    )
    result = paraphraser.paraphrase(text, seed=7)

    assert result.num_edited >= 1
    assert result.paraphrased_text != text
    assert result.mean_edit_nli is not None and result.mean_edit_nli >= 0.85
    assert 0.70 <= result.ppl_ratio <= 1.35

    # Verify locked words were not altered
    decisions_by_word = {d.original_word: d for d in result.decisions}
    assert decisions_by_word["Several"].status == "LOCKED"


def test_epistemic_sentence_not_corrupted(paraphraser):
    text = "The clinical trial did not prove that the new treatment reduced mortality by 15 percent."
    result = paraphraser.paraphrase(text, seed=42)

    assert "not" in result.paraphrased_text
    assert "prove" in result.paraphrased_text
    assert "15" in result.paraphrased_text
