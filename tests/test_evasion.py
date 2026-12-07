"""Unit and integration tests for DetectorEvasionParaphraser, expanded hard locks, tone lock, and fluency gate."""

from __future__ import annotations

import json
import pytest
import spacy

from lowstakes_paraphraser.cli import build_parser
from lowstakes_paraphraser.evasion import (
    DetectorEvasionParaphraser,
    EvasionConfig,
    _fix_indefinite_articles,
    count_ai_tells,
)
from lowstakes_paraphraser.fidelity import (
    audit_fluency,
    audit_tone_lock,
    compute_style_metrics,
    extract_tone_profile,
)
from lowstakes_paraphraser.locks import (
    audit_hard_locks,
    check_antonym_flips,
    extract_hyphenated_compounds,
    extract_salient_domain_terms,
)


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


# ---------------------------------------------------------------------------
# 1. Expanded Hard Locks (compounds, acronyms, antonyms, polarity, negation)
# ---------------------------------------------------------------------------


def test_hard_locks_catch_antonym_and_polarity_flips(nlp):
    assert check_antonym_flips("Trees provide shade in summer.", "Trees provide light in summer.")
    assert check_antonym_flips("Scores exceeded monolingual peers.", "Scores exceeded bilingual peers.")
    assert check_antonym_flips("High humidity slows drying.", "High rainfall slows drying.")
    assert check_antonym_flips("Canopies mitigate urban heat.", "Canopies eliminate urban heat.")
    assert check_antonym_flips("The system is reliable.", "The system is unreliable.")
    assert check_antonym_flips("Only authorized staff may enter.", "Only unauthorized staff may enter.")

    orig = "Tree canopies provide shade and mitigate UHI in human-made structures."
    bad = "Tree canopies provide light and eliminate UHI in concrete buildings."
    viols = audit_hard_locks(orig, bad, nlp, check_domain_terms=True, check_antonyms=True)
    assert any("antonym_flip:shade->light" in v for v in viols)
    assert any("antonym_flip:mitigate->eliminate" in v for v in viols)
    assert any("compound_altered:human-made" in v for v in viols)


def test_hard_locks_preserve_compounds_acronyms_and_true_negations(nlp):
    orig = "PostgreSQL uses write-ahead logging (WAL) and MVCC, and it does not lose committed data."
    assert "write-ahead" in extract_hyphenated_compounds(orig)
    terms = extract_salient_domain_terms(nlp(orig))
    assert "wal" in terms and "mvcc" in terms

    # Dropping acronym or negation must fail
    no_acronym = "PostgreSQL uses write-ahead logging (WAL) and concurrency control, and it does not lose committed data."
    assert any("domain_acronym_missing:mvcc" in v for v in audit_hard_locks(orig, no_acronym, nlp, check_domain_terms=True))

    no_neg = "PostgreSQL uses write-ahead logging (WAL) and MVCC, and it loses committed data."
    assert any("critical_word_altered:not" in v for v in audit_hard_locks(orig, no_neg, nlp, check_domain_terms=True))

    # Rewriting correlative "not only ... but also" is allowed (not a logical negation!)
    corr_orig = "This step not only improves comfort but also builds resilience."
    corr_cand = "This step improves comfort. It also builds resilience."
    assert audit_hard_locks(corr_orig, corr_cand, nlp, check_domain_terms=True, check_antonyms=True) == []


# ---------------------------------------------------------------------------
# 2. Strict Tone & Register Lock
# ---------------------------------------------------------------------------


def test_tone_lock_blocks_contractions_and_slang_in_formal_text():
    formal = (
        "Researchers do not expect rapid adoption until storage costs fall further. "
        "Grid operators will require additional backup capacity during winter peaks."
    )
    with_contraction = (
        "Researchers don't expect rapid adoption until storage costs fall further. "
        "Grid operators'll require additional backup capacity during winter peaks."
    )
    viols = audit_tone_lock(formal, with_contraction)
    assert any(v.startswith("contraction_injected:") for v in viols)

    with_slang = (
        "Researchers do not expect rapid adoption until storage costs fall further. "
        "Folks running the grid will need awesome backup stuff during winter peaks."
    )
    viols_slang = audit_tone_lock(formal, with_slang)
    assert any(v.startswith("slang_injected:") for v in viols_slang)


def test_tone_lock_preserves_casual_register_pov_mood_and_length():
    casual = (
        "I don't think you'll enjoy cooking if it's a chore every night. "
        "Start small, and you're much more likely to keep the habit!"
    )
    stiff = (
        "I do not think you will enjoy cooking if it is a chore every night. "
        "Start small, and you are much more likely to keep the habit!"
    )
    assert "casual_stiffened:contractions_removed" in audit_tone_lock(casual, stiff)

    # POV drift
    pov_orig = "We must invest in our public schools if we want stronger media literacy?"
    pov_bad = "They must invest in their public schools if they want stronger media literacy?"
    viols_pov = audit_tone_lock(pov_orig, pov_bad)
    assert "pov_drift:lost_1st_plural" in viols_pov

    # Mood flip (? and !)
    no_q = "We must invest in our public schools if we want stronger media literacy."
    assert any(v.startswith("mood_flip:questions") for v in audit_tone_lock(pov_orig, no_q))

    decl = "Solar panels lowered peak summer demand across coastal utilities."
    excl = "Solar panels lowered peak summer demand across coastal utilities!"
    assert any(v.startswith("mood_flip:exclamation_added") for v in audit_tone_lock(decl, excl))

    # Latin abbreviation "i.e." must NOT falsely trigger 1st-person "I"
    latin = "The protocol uses stateless tokens, i.e., signed headers, to verify requests."
    prof = extract_tone_profile(latin)
    assert prof.has_1st_singular is False
    assert audit_tone_lock(latin, "The protocol uses stateless tokens, namely signed headers, to verify requests.") == []

    # Word-count fidelity [0.88, 1.12]
    base = " ".join(["word"] * 20) + "."
    too_short = " ".join(["word"] * 15) + "."
    too_long = " ".join(["word"] * 25) + "."
    assert any(v.startswith("length_drift:") for v in audit_tone_lock(base, too_short))
    assert any(v.startswith("length_drift:") for v in audit_tone_lock(base, too_long))


# ---------------------------------------------------------------------------
# 3. Fluency & Human-Grade Prose Gate
# ---------------------------------------------------------------------------


def test_fluency_gate_catches_common_neural_and_syntax_glitches(nlp):
    clean = "Urban parks cool nearby streets by shading pavement and releasing water vapor."
    assert audit_fluency(clean, nlp, orig_text=clean) == []

    cases = [
        ("space_before_punct", "Urban parks cool nearby streets ."),
        ("missing_space_after_punct", "Urban parks cool streets.They also reduce noise."),
        ("broken_mid_sentence_cap", "Urban parks cool streets And reduce noise."),
        ("lowercase_sentence_start", "Urban parks cool streets. they also reduce noise."),
        ("duplicated_word", "Urban parks cool cool nearby streets."),
        ("hallucinated_double_quotes", 'Urban parks "cool" nearby streets.'),
        ("hallucinated_single_quotes", "Urban parks 'cool' nearby streets."),
        ("dangling_semicolon_gerund", "Urban parks shade pavement; it also lowering heat."),
        ("ungrammatical_let_to", "Parks let residents to relax outside."),
        ("subject_verb_agreement", "Urban parks shade pavement. That allow streets to cool."),
        ("ungrammatical_more_well", "Urban parks perform more well in summer."),
        ("ungrammatical_too_gerund", "Urban parks shade pavement, too lowering heat."),
        ("ungrammatical_capable_to", "Urban parks are capable to cool streets."),
        ("ungrammatical_both_inversion", "When planted well, both do they cool streets and reduce noise."),
        ("article_a_before_vowel", "Urban parks follow a older layout."),
        ("repeated_sentence_phrase", "Leaves release water vapor through transpiration and cool air through transpiration."),
        ("sentence_fragment", "Urban parks shade pavement. Very cool trees."),
        ("sentence_fragment", "Urban parks shade pavement. The difference between moving fast and moving well."),
    ]
    for expected_tag, bad_text in cases:
        viols = audit_fluency(bad_text, nlp, orig_text=clean)
        assert any(expected_tag in v for v in viols), f"Expected {expected_tag} in {viols} for: {bad_text!r}"


# ---------------------------------------------------------------------------
# 4. AI Tells, Burstiness Metrics, & CLI Parser
# ---------------------------------------------------------------------------


def test_ai_tells_and_style_metrics():
    ai_like = (
        "Additionally, this paradigm plays a crucial role in fostering innovation, "
        "leading to robust outcomes. Moreover, it not only enhances efficiency but also "
        "leverages transformative workflows."
    )
    plain = "This method helps teams work faster. It saves time and cuts waste across projects."
    assert count_ai_tells(ai_like) > count_ai_tells(plain)

    uniform = "Short sentence with ten words right here in this spot. Another sentence with ten words right here in this spot."
    bursty = "Short sentence here. This much longer second sentence explores several interconnected details about urban transit networks, seasonal ridership fluctuations, and scheduling."
    assert compute_style_metrics(bursty)["sent_len_sd"] > compute_style_metrics(uniform)["sent_len_sd"] + 6.0

    # Em-dashes count as AI tells; indefinite article fixup handles a/an agreement cleanly
    assert count_ai_tells("Tools push back—slowing thought—to help ideas form.") >= 2
    assert _fix_indefinite_articles("In an setting with a obstacle and a hour of an unique work") == (
        "In a setting with an obstacle and an hour of a unique work"
    )


def test_cli_parser_supports_evasion_mode():
    parser = build_parser()
    default_args = parser.parse_args(["--text", "Hello world."])
    assert default_args.mode == "synthid"

    ev_args = parser.parse_args(["--mode", "evasion", "--effort", "fast", "--diagnose", "--text", "Hello world."])
    assert ev_args.mode == "evasion"
    assert ev_args.effort == "fast"
    assert ev_args.diagnose is True


# ---------------------------------------------------------------------------
# 5. End-to-End Integration Test (Real DetectorEvasionParaphraser, effort='fast')
# ---------------------------------------------------------------------------


def test_evasion_paraphraser_end_to_end_locks_and_fidelity():
    passage = (
        "Neural machine translation (NMT) significantly outperformed phrase-based statistical systems in 2016. "
        "First, NMT utilizes deep learning techniques to model complex relationships between words and phrases, "
        "capturing nuanced linguistic structures that traditional methods often miss. "
        "Second, NMT employs bidirectional LSTM networks, allowing for better handling of long-range dependencies. "
        'As one review noted, "end-to-end training simplified deployment" across 14 language pairs.'
    )
    cfg = EvasionConfig(effort="fast", device="auto", seed=42)
    paraphraser = DetectorEvasionParaphraser(cfg)
    result = paraphraser.paraphrase(passage, seed=42)

    assert result.mode == "detector_evasion"
    assert result.hard_lock_violations == []
    assert result.tone_violations == []
    assert result.fluency_violations == []
    assert result.min_chunk_nli >= 0.96
    assert result.max_nli_contra <= 0.02
    assert result.bge_similarity >= 0.94
    assert 0.88 <= result.length_ratio <= 1.12
    assert '"end-to-end training simplified deployment"' in result.paraphrased_text
    assert "(NMT)" in result.paraphrased_text
    assert "2016" in result.paraphrased_text
    assert "14" in result.paraphrased_text
    assert "LSTM" in result.paraphrased_text

    # Ensure full serialization works cleanly for CLI --json and FastAPI server
    serialized = json.dumps(result.to_dict())
    parsed = json.loads(serialized)
    assert parsed["mode"] == "detector_evasion"
    assert parsed["paraphrased_text"] == result.paraphrased_text
