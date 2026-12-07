"""Exercise the web server with a lightweight model connected through its lifespan."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from lowstakes_paraphraser import EvasionResult, ParaphraseResult, TokenDecision
from lowstakes_paraphraser.paraphraser import CandidateEval, SyntaxDecision
from lowstakes_paraphraser.server import create_app, main


class FakeParaphraser:
    def __init__(self, config):
        self.config = config
        self.calls = []

    def paraphrase(self, text, seed=None):
        self.calls.append((text, seed, self.config.custom_locked_terms.copy(),
                           self.config.max_edit_fraction, self.config.sampling_strategy))
        if text == "raise":
            raise RuntimeError("fake inference failure")
        candidate = CandidateEval("chilly", 0.1, -1.0, emb_sim=0.98, nli_min=0.97, accepted=True)
        return ParaphraseResult(
            original_text=text,
            paraphrased_text=text.replace("cold", "chilly"),
            decisions=[
                TokenDecision(0, 0, "cold", "EDITED", "chilly", "valid_alts=1", candidates=[candidate]),
                TokenDecision(0, 1, "day", "LOCKED", reason="custom_locked"),
            ],
            num_alpha_words=2,
            num_locked=1,
            num_edited=1,
            edit_rate=0.5,
            mean_edit_nli=0.97,
            orig_ppl=20.0,
            paraphrased_ppl=21.0,
            ppl_ratio=1.05,
            mean_edit_emb_sim=0.98,
            num_eligible_words=1,
            eligible_edit_rate=1.0,
            num_syntax_edits=1,
            mean_edit_ripple=0.1,
            syntax_decisions=[SyntaxDecision(0, "phrase", "in order to", "to", 0.99, 0.99, 0.0, 1.04)],
        )


def wait_for(predicate):
    deadline = monotonic() + 5
    while not predicate():
        assert monotonic() < deadline, "Timed out waiting for the server"
        sleep(0.01)


@pytest.fixture
def web_client():
    instances = []

    def factory(config):
        instance = FakeParaphraser(config)
        instances.append(instance)
        return instance

    with TestClient(create_app(device="cpu", paraphraser_factory=factory)) as client:
        wait_for(lambda: client.get("/api/health").json()["status"] == "ready")
        yield client, instances[0]
    assert len(instances) == 1


def test_index_and_cors(web_client):
    client, _ = web_client
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert "Lowstakes Paraphraser" in response.text
    assert "Word Diff" in response.text

    preflight = client.options("/api/paraphrase", headers={
        "Origin": "http://chloe",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "*"


def test_health_during_startup():
    loading = Event()
    release = Event()

    def factory(config):
        loading.set()
        assert release.wait(5)
        return FakeParaphraser(config)

    with TestClient(create_app(device="cpu", paraphraser_factory=factory)) as client:
        try:
            assert loading.wait(5)
            response = client.get("/api/health")
            assert response.status_code == 200
            health = response.json()
            assert health == {
                "status": "loading", "error": None, "hostname": health["hostname"],
                "device": "cpu", "gpu_name": None, "torch_version": health["torch_version"],
                "hip_version": health["hip_version"], "preset": "human_first", "busy": False,
            }
            assert health["hostname"] and health["torch_version"]
            assert client.get("/").status_code == 200
            assert client.post("/api/paraphrase", json={"text": "cold day"}).status_code == 503
        finally:
            release.set()
        wait_for(lambda: client.get("/api/health").json()["status"] == "ready")


def test_validation_does_not_call_model(web_client):
    client, fake = web_client
    invalid_bodies = [
        {},
        {"text": ""},
        {"text": " \n\t"},
        {"text": "cold day", "seed": 1.5},
        {"text": "cold day", "seed": True},
        {"text": "cold day", "custom_locked_terms": "day"},
        {"text": "cold day", "max_edit_fraction": -0.1},
        {"text": "cold day", "max_edit_fraction": 1.1},
        {"text": "cold day", "sampling_strategy": "other"},
    ]
    for body in invalid_bodies:
        assert client.post("/api/paraphrase", json=body).status_code == 422, body
    assert fake.calls == []


def test_paraphrase_returns_stats_and_isolates_overrides(web_client):
    client, fake = web_client
    response = client.post("/api/paraphrase", json={
        "text": " cold day\n", "seed": 0, "custom_locked_terms": [" day ", "day", ""],
        "max_edit_fraction": 0.0, "sampling_strategy": "weighted",
    })
    assert response.status_code == 200
    result = response.json()
    assert result["original"] == " cold day\n"
    assert result["paraphrased"] == " chilly day\n"
    assert result["seed"] == 0
    assert result["elapsed_seconds"] >= 0
    assert (result["orig_ppl"], result["paraphrased_ppl"], result["ppl_ratio"]) == (20.0, 21.0, 1.05)
    assert result["num_eligible_words"] == result["num_edited"] == result["num_syntax_edits"] == 1
    assert result["edit_rate"] == 0.5
    assert result["eligible_edit_rate"] == 1.0
    assert result["mean_edit_nli"] == 0.97
    assert result["mean_edit_emb_sim"] == 0.98
    assert result["mean_edit_ripple"] == 0.1
    assert result["syntax_decisions"][0]["replacement_span"] == "to"
    assert [d["status"] for d in result["decisions"]] == ["EDITED"]
    assert result["decisions"][0]["candidates"][0]["nli_min"] == 0.97
    assert fake.calls == [(" cold day\n", 0, {"day"}, 0.0, "weighted")]

    response = client.post("/api/paraphrase?include_all_decisions=true", json={"text": "cold day", "seed": None})
    assert response.status_code == 200
    result = response.json()
    assert isinstance(result["seed"], int)
    assert [d["status"] for d in result["decisions"]] == ["EDITED", "LOCKED"]
    assert fake.calls[-1] == ("cold day", result["seed"], set(), 0.30, "uniform")


def test_startup_error():
    def fail(_config):
        raise RuntimeError("fake load failure")

    with TestClient(create_app(device="cpu", paraphraser_factory=fail)) as client:
        wait_for(lambda: client.get("/api/health").json()["status"] == "error")
        health = client.get("/api/health").json()
        assert health["error"] == "RuntimeError: fake load failure"
        assert health["busy"] is False
        response = client.post("/api/paraphrase", json={"text": "cold day"})
        assert response.status_code == 503
        assert response.json()["detail"] == health["error"]


def test_inference_error_restores_configuration(web_client):
    client, fake = web_client
    response = client.post("/api/paraphrase", json={
        "text": "raise", "custom_locked_terms": ["day"], "max_edit_fraction": 0.1, "sampling_strategy": "weighted",
    })
    assert response.status_code == 500
    assert "fake inference failure" in response.json()["detail"]
    health = client.get("/api/health").json()
    assert health["status"] == "ready"
    assert health["busy"] is False
    assert client.post("/api/paraphrase", json={"text": "cold day", "seed": -1}).status_code == 200
    assert fake.calls[-1] == ("cold day", -1, set(), 0.30, "uniform")


def test_concurrent_requests_use_one_worker():
    entered = Event()
    release = Event()
    started = []

    class BlockingParaphraser(FakeParaphraser):
        def paraphrase(self, text, seed=None):
            started.append(text)
            if text == "first":
                entered.set()
                assert release.wait(5)
            return super().paraphrase(text, seed=seed)

    app = create_app(device="cpu", paraphraser_factory=BlockingParaphraser)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as browsers:
        wait_for(lambda: client.get("/api/health").json()["status"] == "ready")
        first = browsers.submit(client.post, "/api/paraphrase", json={"text": "first"})
        try:
            assert entered.wait(5)
            second = browsers.submit(client.post, "/api/paraphrase", json={"text": "second"})
            wait_for(lambda: app.state.model.pending == 2)
            assert started == ["first"]
            assert client.get("/api/health").json()["busy"] is True
        finally:
            release.set()
        assert first.result(5).status_code == second.result(5).status_code == 200
        assert started == ["first", "second"]
        assert client.get("/api/health").json()["busy"] is False


def test_cli_applies_environment_and_explicit_flags(monkeypatch):
    launches = []
    monkeypatch.setattr("lowstakes_paraphraser.server.uvicorn.run", lambda app, **options: launches.append(options))
    monkeypatch.setattr("lowstakes_paraphraser.server.create_app", lambda *, device: launches.append(device))
    for name in ("HOST", "PORT", "DEVICE"):
        monkeypatch.delenv(f"LOWSTAKES_{name}", raising=False)
    main([])
    assert launches == ["auto", {"host": "0.0.0.0", "port": 8000, "workers": 1}]
    launches.clear()

    monkeypatch.setenv("LOWSTAKES_HOST", "127.0.0.1")
    monkeypatch.setenv("LOWSTAKES_PORT", "8010")
    monkeypatch.setenv("LOWSTAKES_DEVICE", "cpu")
    main([])
    assert launches == ["cpu", {"host": "127.0.0.1", "port": 8010, "workers": 1}]
    launches.clear()

    main(["--host", "0.0.0.0", "--port", "9000", "--device", "cuda:0"])
    assert launches == ["cuda:0", {"host": "0.0.0.0", "port": 9000, "workers": 1}]


class FakeEvasionParaphraser:
    def __init__(self, config):
        self.config = config
        self.calls = []

    def paraphrase(self, text, seed=None):
        self.calls.append((text, seed, self.config.effort, self.config.custom_locked_terms.copy()))
        return EvasionResult(
            original_text=text,
            paraphrased_text=text.replace("cold", "brisk"),
            mode="detector_evasion",
            effort=self.config.effort,
            elapsed_seconds=0.1,
            mean_nli_min=0.99,
            min_chunk_nli=0.99,
            max_nli_contra=0.001,
            bge_similarity=0.98,
            orig_word_count=2,
            paraphrased_word_count=2,
            length_ratio=1.0,
            orig_sent_len_sd=5.0,
            paraphrased_sent_len_sd=11.5,
            orig_surprisal_sd=2.5,
            paraphrased_surprisal_sd=3.1,
            orig_ppl=22.0,
            paraphrased_ppl=34.0,
            ppl_ratio=1.54,
            desklib_prob_before=0.99,
            desklib_prob_after=0.08,
            radar_prob_before=0.95,
            radar_prob_after=0.11,
            num_alpha_words=2,
            num_locked=1,
            num_edited=1,
            edit_rate=0.5,
            num_eligible_words=2,
            eligible_edit_rate=0.5,
            num_syntax_edits=1,
        )


def test_evasion_mode_lazy_load_and_override_isolation():
    evasion_instances = []

    def evasion_factory(config):
        inst = FakeEvasionParaphraser(config)
        evasion_instances.append(inst)
        return inst

    app = create_app(device="cpu", paraphraser_factory=FakeParaphraser, evasion_factory=evasion_factory)
    with TestClient(app) as client:
        wait_for(lambda: client.get("/api/health").json()["status"] == "ready")
        # Not loaded until first detector_evasion request
        assert len(evasion_instances) == 0

        # Invalid mode/effort rejected with 422
        assert client.post("/api/paraphrase", json={"text": "cold day", "mode": "unknown"}).status_code == 422
        assert client.post("/api/paraphrase", json={"text": "cold day", "mode": "detector_evasion", "effort": "max"}).status_code == 422
        assert len(evasion_instances) == 0

        # First detector_evasion call lazily loads once and isolates overrides
        resp = client.post("/api/paraphrase", json={
            "text": "cold day",
            "mode": "detector_evasion",
            "effort": "fast",
            "seed": 7,
            "custom_locked_terms": [" day "],
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "detector_evasion"
        assert body["effort"] == "fast"
        assert body["paraphrased"] == "brisk day"
        assert body["desklib_prob_after"] == 0.08
        assert body["radar_prob_after"] == 0.11
        assert len(evasion_instances) == 1
        assert evasion_instances[0].calls[-1] == ("cold day", 7, "fast", {"day"})

        # Subsequent call without effort/custom_locked_terms sees restored defaults
        resp2 = client.post("/api/paraphrase", json={"text": "cold day", "mode": "detector_evasion", "seed": 8})
        assert resp2.status_code == 200
        assert evasion_instances[0].calls[-1] == ("cold day", 8, "balanced", set())

        # Index exposes Mode & Effort controls
        html = client.get("/").text
        assert "Frontier Detector Evasion" in html
        assert 'id="effort"' in html
