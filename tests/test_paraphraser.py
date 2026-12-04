"""Comprehensive unit and integration tests for hard locks, semantic/PPL gates, syntax, watermark, and CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import spacy

from lowstakes_paraphraser import cli
from lowstakes_paraphraser.config import ParaphraserConfig
from lowstakes_paraphraser.locks import (
    audit_hard_locks,
    compute_document_topic_nouns,
    evaluate_sentence_locks,
)
from lowstakes_paraphraser.paraphraser import LowStakesParaphraser, SyntaxDecision
from lowstakes_paraphraser.scorers import MLMCandidate, MLMPositionResult
from lowstakes_paraphraser.syntax import propose_syntax_candidates
from lowstakes_paraphraser.watermark import KirchenbauerWatermarker, SynthIDTextWatermarker


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


@pytest.fixture(scope="module")
def paraphraser():
    # Fast deterministic fixture with neural_syntax disabled for quick unit tests
    return LowStakesParaphraser(ParaphraserConfig(neural_syntax_model=None, seed=42))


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


def test_locks_protect_discourse_connectors(nlp):
    text = "However, the results remained stable. Nevertheless, further study is needed."
    doc = nlp(text)
    sents = list(doc.sents)
    locks_0 = evaluate_sentence_locks(sents[0], ParaphraserConfig())
    locks_1 = evaluate_sentence_locks(sents[1], ParaphraserConfig())

    assert locks_0[0].locked and locks_0[0].reason == "logical_or_epistemic"
    assert locks_1[0].locked and locks_1[0].reason == "logical_or_epistemic"


def test_topic_nouns_locked_when_repeated(nlp):
    text = (
        "The algorithm runs quickly. This algorithm scales well. "
        "Finally, the algorithm avoids memory leaks."
    )
    doc = nlp(text)
    topic_nouns = compute_document_topic_nouns(doc, min_count=3)
    assert "algorithm" in topic_nouns


def test_audit_hard_locks_detects_all_violation_types(nlp):
    orig = 'In 2024, Albert Einstein never proved "relativity" with 15 tests (Smith, 2020).'
    assert audit_hard_locks(orig, orig, nlp) == []

    # Quote altered
    v_quote = audit_hard_locks(orig, orig.replace('"relativity"', '"gravity"'), nlp)
    assert any(v.startswith("quote_altered") for v in v_quote)

    # Parenthetical citation altered
    v_paren = audit_hard_locks(orig, orig.replace("(Smith, 2020)", "(Jones, 2020)"), nlp)
    assert any(v.startswith("paren_altered") for v in v_paren)

    # Number missing
    v_num = audit_hard_locks(orig, orig.replace("15", "20"), nlp)
    assert any(v.startswith("number_missing:15") for v in v_num)

    # Named entity missing
    v_ent = audit_hard_locks(orig, orig.replace("Albert Einstein", "Isaac Newton"), nlp)
    assert any(v.startswith("entity_missing:PERSON") for v in v_ent)

    # Negation & epistemic verb altered
    v_crit = audit_hard_locks(orig, orig.replace("never proved", "always showed"), nlp)
    assert any("never" in v for v in v_crit)
    assert any("proved" in v for v in v_crit)


@pytest.mark.parametrize(("opening", "closing"), [("'", "'"), ("‘", "’")])
def test_audit_distinguishes_apostrophes_from_single_quotes(nlp, opening, closing):
    quote = f"{opening}not the shop{closing}s finest hour{closing}"
    orig = f"The baker{closing}s note wasn{closing}t ready. She called it {quote}."
    assert audit_hard_locks(orig, orig.replace("note", "letter"), nlp) == []
    violations = audit_hard_locks(orig, orig.replace("finest", "busiest"), nlp)
    assert f"quote_altered:{quote}" in violations


def test_paraphrase_rolls_back_edits_inside_a_cross_sentence_quote(nlp):
    text = 'The crew called it "A difficult start. The quiet ending was welcome."\n\nIt rained heavily.'
    service = LowStakesParaphraser.__new__(LowStakesParaphraser)
    service.config = ParaphraserConfig(
        neural_syntax_model=None, max_syntax_edits_per_sentence=1,
        max_edit_fraction=0.5, randomize_edit_order=False, require_pos_match=False,
    )
    service.nlp = nlp
    service.embedder = None
    service.neural_syntax = None
    service.causal = SimpleNamespace(
        evaluate=lambda text: SimpleNamespace(perplexity=36.0 if "hard start" in text else 35.0),
        downstream_ripple=lambda **kwargs: 0.2,
        device=SimpleNamespace(type="cpu"),
    )
    service.nli = SimpleNamespace(
        score_batch=lambda orig, candidates: [
            (score, score, score, 0.0)
            for score in (0.91 if "hard start" in cand else 0.99 for cand in candidates)
        ],
    )
    swaps = {"crew": "team", "difficult": "hard", "heavily": "steadily"}

    def propose(*, orig_word, **kwargs):
        candidates = [MLMCandidate(swaps[orig_word], 0.1, -2.3, 0.0)] if orig_word in swaps else []
        return MLMPositionResult(1.0, -2.3, candidates)

    def rewrite(*, sent_idx, current_sent, **kwargs):
        if sent_idx != 1:
            return current_sent, None
        return current_sent.replace("quiet", "calm"), SyntaxDecision(
            sent_idx, "phrase", "quiet", "calm", None, 0.99, 0.0, 1.0,
        )

    service.mlm = SimpleNamespace(propose=propose)
    service._try_syntax_variation = rewrite
    result = service.paraphrase(text)

    assert result.paraphrased_text == text.replace("crew", "team").replace("heavily", "steadily")
    assert audit_hard_locks(text, result.paraphrased_text, nlp) == []
    assert result.num_syntax_edits == 0
    assert result.syntax_decisions == []
    assert result.num_edited == 2
    assert [(d.original_word, d.replacement) for d in result.decisions if d.status == "EDITED"] == [
        ("crew", "team"), ("heavily", "steadily"),
    ]
    assert result.mean_edit_nli == pytest.approx(0.99)
    assert result.paraphrased_ppl == 35.0
    assert result.ppl_ratio == 1.0
    reverted = next(d for d in result.decisions if d.original_word == "difficult")
    assert reverted.reason == "reverted_doc_hard_locks"
    assert reverted.replacement is None


def test_rule_syntax_proposals_discourse_phrase_and_clause_reorder(nlp):
    # Discourse connector (polarity-preserving)
    s_disc = next(nlp("However, the experiment produced clear results.").sents)
    c_disc = propose_syntax_candidates(s_disc)
    assert any(c.kind == "discourse" and c.replacement_span == "Nevertheless" for c in c_disc)
    assert not any(c.replacement_span in {"Moreover", "Similarly"} for c in c_disc)

    # Multi-word phrase equivalence
    s_phr = next(nlp("Engineers carry out regular checks in order to maintain safety.").sents)
    c_phr = propose_syntax_candidates(s_phr)
    assert any(c.kind == "phrase" and c.replacement_span in {"conduct", "perform"} for c in c_phr)
    assert any(c.kind == "phrase" and c.replacement_span == "to" for c in c_phr)

    # Clause reordering (fronted -> trailing)
    s_cls = next(nlp("Although the storm delayed traffic, commuters arrived safely before noon.").sents)
    c_cls = propose_syntax_candidates(s_cls)
    assert any(c.kind == "clause_reorder" and ", although the storm delayed traffic." in c.rewritten_sentence for c in c_cls)


@pytest.mark.parametrize(("text", "sentence_count"), [
    ("  First sentence.\n\nSecond sentence.\t\n", 2),
    ("first fragment\r\n \r\nsecond fragment", 2),
    ("\t\n \n", 0),
])
def test_paraphrase_keeps_paragraph_separators_outside_rewrites(nlp, text, sentence_count):
    service = LowStakesParaphraser.__new__(LowStakesParaphraser)
    service.config = ParaphraserConfig(
        neural_syntax_model=None, max_syntax_edits_per_sentence=1, eligible_pos=(),
    )
    service.nlp = nlp
    service.embedder = None
    service.neural_syntax = None
    service.causal = SimpleNamespace(
        evaluate=lambda text: SimpleNamespace(perplexity=35.0),
        device=SimpleNamespace(type="cpu"),
    )
    if "fragment" in text:
        assert len(list(nlp(text).sents)) == 1

    def rewrite(*, sent_idx, current_sent, **kwargs):
        assert current_sent and current_sent == current_sent.strip()
        rewritten = " ".join(current_sent.split()).replace("sentence", "line").replace("fragment", "line")
        return rewritten, SyntaxDecision(
            sent_idx, "phrase", current_sent, rewritten, None, 0.99, 0.0, 1.0,
        )

    service._try_syntax_variation = rewrite
    result = service.paraphrase(text)
    assert result.paraphrased_text == text.replace("sentence", "line").replace("fragment", "line")
    assert result.num_syntax_edits == sentence_count


def test_end_to_end_paraphrase_preserves_meaning_and_ppl_band(paraphraser):
    text = (
        "The weather today was cold and overcast, making the long walk across campus "
        "feel unusually quiet. Several students hurried toward the library to finish "
        "their assignments before the evening lecture began."
    )
    result = paraphraser.paraphrase(text, seed=7)

    assert result.num_edited >= 1
    assert result.paraphrased_text != text
    assert result.mean_edit_nli is not None and result.mean_edit_nli >= 0.90
    assert result.mean_edit_emb_sim is not None and result.mean_edit_emb_sim >= 0.93
    assert 0.85 <= result.ppl_ratio <= 1.18
    assert audit_hard_locks(text, result.paraphrased_text, paraphraser.nlp) == []

    decisions_by_word = {d.original_word: d for d in result.decisions}
    assert decisions_by_word["Several"].status == "LOCKED"


def test_semantic_lock_rejects_loose_swaps_and_pos_mismatches(paraphraser):
    orig = "The weather today was cold and overcast, making the long walk across campus feel unusually quiet."
    orig_emb = paraphraser.embedder.embed_sentence(orig)
    idx_cold = orig.index("cold")
    (sim_chilly, span_chilly), (sim_cloudy, span_cloudy) = paraphraser.embedder.score_batch(
        orig_sent_emb=orig_emb,
        current_sent=orig,
        cur_start=idx_cold,
        cur_end=idx_cold + len("cold"),
        cand_sents=[
            orig.replace("cold", "chilly", 1),
            orig.replace("cold", "cloudy", 1),
        ],
        cand_words=["chilly", "cloudy"],
    )
    assert sim_chilly > sim_cloudy
    assert span_chilly > span_cloudy

    # POS/morphology check rejects singular->plural noun swap
    sent = "The clinical trial did not prove that the new treatment reduced mortality."
    doc = paraphraser.nlp(sent)
    trial_tok = next(t for t in doc if t.text == "trial")
    ok, reason = paraphraser._matches_pos_and_morph(
        trial_tok,
        sent.replace("trial", "trials", 1),
        sent.index("trial"),
        "trials",
    )
    assert not ok
    assert reason.startswith("morph_mismatch")


def test_ppl_and_ripple_scorer(paraphraser):
    orig = "The weather today was cold and overcast, making the long walk across campus feel unusually quiet."
    good = orig.replace("cold", "chilly", 1)
    bad = orig.replace("cold", "xylophone", 1)

    ev_orig = paraphraser.causal.evaluate(orig)
    ev_good = paraphraser.causal.evaluate(good)
    ev_bad = paraphraser.causal.evaluate(bad)

    assert (ev_good.perplexity / ev_orig.perplexity) < (ev_bad.perplexity / ev_orig.perplexity)
    idx = orig.index("cold")
    rip_good = paraphraser.causal.downstream_ripple(ev_orig, ev_good, idx + 4, idx + 6)
    rip_bad = paraphraser.causal.downstream_ripple(ev_orig, ev_bad, idx + 4, idx + 9)
    assert rip_good < rip_bad


def test_epistemic_sentence_not_corrupted(paraphraser):
    text = (
        "The clinical trial did not prove that the new treatment reduced mortality by 15 percent. "
        "Nevertheless, researchers observed a noticeable decline in hospital readmissions."
    )
    result = paraphraser.paraphrase(text, seed=42)

    assert "not" in result.paraphrased_text
    assert "prove" in result.paraphrased_text
    assert "15" in result.paraphrased_text
    # Contrastive polarity must be preserved (never flipped to additive)
    assert any(w in result.paraphrased_text for w in ("Nevertheless", "However", "Nonetheless"))
    assert "Similarly" not in result.paraphrased_text
    assert "Moreover" not in result.paraphrased_text


def test_kirchenbauer_watermark_generate_and_detect(paraphraser):
    wm = KirchenbauerWatermarker(
        model=paraphraser.causal.model,
        tokenizer=paraphraser.causal.tokenizer,
        gamma=0.25,
        delta=2.5,
        device=str(paraphraser.causal.device),
    )
    wm_text = wm.generate("In recent years, scientists studying climate patterns have observed that", max_new_tokens=60, seed=7)
    wm_score = wm.detect(wm_text)
    unwm_score = wm.detect(
        "The weather today was cold and overcast, making the long walk across campus feel unusually quiet. "
        "Several students hurried toward the library to finish their assignments before the evening lecture began."
    )
    assert wm_score.z_score >= 2.5
    assert wm_score.z_score > unwm_score.z_score


def test_synthid_text_watermark_generate_and_detect(paraphraser):
    wm = SynthIDTextWatermarker(
        model=paraphraser.causal.model,
        tokenizer=paraphraser.causal.tokenizer,
        num_layers=30,
        ngram_len=4,
        device=str(paraphraser.causal.device),
    )
    wm_text = wm.generate(
        "In recent years, scientists studying climate patterns have observed that",
        max_new_tokens=60,
        temperature=0.95,
        top_k=100,
        seed=7,
    )
    wm_score = wm.detect(wm_text)
    unwm_score = wm.detect(
        "The weather today was cold and overcast, making the long walk across campus feel unusually quiet. "
        "Several students hurried toward the library to finish their assignments before the evening lecture began."
    )
    assert wm_score.mean_g > 0.52
    assert wm_score.z_score > unwm_score.z_score


def test_cli_json_and_diagnose_modes(capsys, monkeypatch, paraphraser):
    # Reuse already-loaded paraphraser fixture to keep CLI test fast
    monkeypatch.setattr(cli, "LowStakesParaphraser", lambda _cfg: paraphraser)

    sample = "The weather today was cold and overcast, making the long walk across campus feel unusually quiet."
    rc_json = cli.main(["--text", sample, "--json", "--no-syntax", "--seed", "42"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["original_text"] == sample
    assert "paraphrased_text" in payload and "ppl_ratio" in payload

    rc_diag = cli.main(["--text", sample, "--diagnose", "--no-syntax", "--seed", "42"])
    assert rc_diag == 0
    diag_out = capsys.readouterr().out
    assert "Token-Level Low-Stakes Diagnostics" in diag_out


def test_ai_tell_removal_and_true_lock_preservation(paraphraser):
    # Verify syntax proposals cover all 4 AI-tell categories
    doc = paraphraser.nlp(
        "It is worth noting that teams delve into a tapestry of data—across silos—to unlock not just speed, "
        "but also reliability across past, present, and future work, leading to better results."
    )
    sent = next(doc.sents)
    cands = propose_syntax_candidates(sent)
    kinds = {c.kind for c in cands}
    assert "hedging" in kinds
    assert "em_dash" in kinds
    assert "ai_buzzword" in kinds
    assert "contrast_formula" in kinds
    assert "triad" in kinds
    assert "cadence_split" in kinds

    # Verify correlative contrast rewrite passes audit_hard_locks, while true negation/quantifier drop FAILS
    orig_corr = "This approach improves not just speed, but also reliability, and it did not prove that only 15% failed."
    good_cand = "This approach improves speed as well as reliability, and it did not prove that only 15% failed."
    bad_neg = "This approach improves speed as well as reliability, and it did prove that only 15% failed."
    bad_quant = "This approach improves speed as well as reliability, and it did not prove that 15% failed."
    assert audit_hard_locks(orig_corr, good_cand, paraphraser.nlp) == []
    assert any("not" in v for v in audit_hard_locks(orig_corr, bad_neg, paraphraser.nlp))
    assert any("only" in v for v in audit_hard_locks(orig_corr, bad_quant, paraphraser.nlp))

    # End-to-end paraphrase removes AI tells while keeping true hard locks intact
    sample = (
        "Modern teams delve into analytics—often across silos—to improve daily decisions. "
        "Additionally, the system unlocks faster reviews across teams. "
        "The study did not prove that only 15% of users failed—it simply highlighted a gap."
    )
    res = paraphraser.paraphrase(sample, seed=42)
    assert audit_hard_locks(sample, res.paraphrased_text, paraphraser.nlp) == []
    assert "—" not in res.paraphrased_text
    assert "delve" not in res.paraphrased_text.lower()
    assert "unlocks" not in res.paraphrased_text.lower()
    assert "not prove" in res.paraphrased_text.lower()
    assert "only 15%" in res.paraphrased_text.lower()
