"""T15: the FastAPI service (docs/02 §3.11).

The service runs the batch pipeline's own loop, so these tests are about the
contract around it: what a caller is told, what the service refuses to claim,
and what it refuses to start without.
"""
from __future__ import annotations

import json
import threading

import pytest
from fastapi.testclient import TestClient

from brandforge.data.kit import load_kit
from brandforge.eval.composite import NotCalibratedError
from brandforge.gen.pipeline import LCM_ADAPTER, SdxlGenerator
from brandforge.serve import api as A
from tests.fixtures.loop_world import TEST_PARAMS, ScriptedScorer, Ticker
from tests.fixtures.stub_backends import StubPipe, StubScheduler
from tests.fixtures.synthetic_kit import build_prompt_project

CONFIG = {
    "brands": ["a", "b"],
    "models": {"sdxl": "stabilityai/stable-diffusion-xl-base-1.0"},
    "generation": {"modes": {"lora": {"steps": 30, "cfg": 6.0, "adapter_weight": 1.0},
                             "lora_lcm": {"steps": 4, "cfg": 1.5, "adapter_weight": 1.0}}},
    "loop": {"max_attempts": 3, "style_weight_step": 0.1, "style_weight_max": 1.2},
}


def make_service(tmp_path, *, verdicts="pass", signer=None, brands=("a", "b")):
    brands_dir, _ = build_prompt_project(tmp_path, brands=brands, slot_size=12, n_val=2, n_test=2)
    pipe = StubPipe()
    generator = SdxlGenerator(pipe, config=CONFIG, brands_dir=brands_dir,
                              sync=lambda: None, clock=Ticker(0.5),
                              lcm_scheduler=lambda _config: StubScheduler("lcm"))
    for brand in brands:
        generator._loaded_adapters.add(f"brand_{brand}")
    generator._loaded_adapters.add(LCM_ADAPTER)      # Service.load() loads it too
    scorer = ScriptedScorer(default=verdicts)
    service = A.Service(
        config=CONFIG,
        kits={b: load_kit(b, brands_dir) for b in brands},
        params=TEST_PARAMS,
        generator=generator,
        scorer=scorer,
        serve_dir=tmp_path / "runs" / "serve",
        signer=signer,
    )
    return service, pipe, scorer


@pytest.fixture
def client(tmp_path):
    service, pipe, scorer = make_service(tmp_path)
    return TestClient(A.create_app(service)), service, pipe, scorer


# --------------------------------------------------------------------------- #
# the simple endpoints


def test_health_reports_what_the_service_can_actually_do(client):
    http, _, _, _ = client
    body = http.get("/health").json()
    assert body == {
        "status": "ok", "brands": ["a", "b"], "calibrated": True,
        "threshold": TEST_PARAMS.threshold, "c2pa": False,
        "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
        # A real service says so: only `brandforge.serve.demo` sets this.
        "demo": False, "demo_note": None,
    }


def test_brands_lists_the_kits_the_service_was_started_with(client):
    http, _, _, _ = client
    body = http.get("/brands").json()
    assert [b["id"] for b in body] == ["a", "b"]
    assert body[0]["trigger"]
    assert len(body[0]["palette"]) == len(body[0]["palette_words"])


# --------------------------------------------------------------------------- #
# generate


def test_a_passing_request_returns_an_image_and_its_scores(client):
    http, _, _, _ = client
    response = http.post("/generate", json={"brand_id": "a", "prompt": "a kayak on a lake", "seed": 7})
    assert response.status_code == 200
    body = response.json()
    assert body["accepted"] is True
    assert body["attempts"] == 1
    assert body["seed"] == 7
    assert body["image_path"].endswith(f"{body['request_id']}.png")
    assert body["flagged_image_path"] is None
    assert body["scores"]["passed"] is True
    assert body["scores"]["threshold"] == TEST_PARAMS.threshold
    assert body["gpu_seconds"] == pytest.approx(
        body["generation_seconds"] + body["evaluation_seconds"]
    )
    assert body["c2pa"] is False and body["c2pa_note"] == "no signer configured"


def test_the_image_the_response_names_is_on_disk(client):
    from pathlib import Path

    http, _, _, _ = client
    body = http.post("/generate", json={"brand_id": "a", "prompt": "a kayak"}).json()
    assert Path(body["image_path"]).exists()


def test_the_loop_retries_and_the_response_shows_every_attempt(client):
    """Same policy as `make loop`: a palette failure appends the palette words."""
    http, _, _, scorer = client
    scorer.default = ["palette", "palette", "pass"]
    body = http.post("/generate", json={"brand_id": "a", "prompt": "a kayak"}).json()
    assert body["accepted"] is True
    assert body["attempts"] == 3
    assert [a["attempt"] for a in body["attempt_log"]] == [1, 2, 3]
    assert body["attempt_log"][0]["fail_reasons"] == ["palette"]
    assert "appended palette words" in body["attempt_log"][0]["next_fix"]
    assert body["attempt_log"][-1]["passed"] is True
    assert len({a["seed"] for a in body["attempt_log"]}) == 3


def test_a_style_failure_raises_the_adapter_weight_like_the_batch_loop(client):
    http, _, _, scorer = client
    scorer.default = ["style", "pass"]
    body = http.post("/generate", json={"brand_id": "a", "prompt": "a kayak"}).json()
    weights = [a["adapter_weight"] for a in body["attempt_log"]]
    assert weights == [1.0, 1.1]


def test_a_request_that_never_passes_is_not_served_as_a_result(client):
    """`image_path` stays null; the best attempt is named separately."""
    http, _, _, scorer = client
    scorer.default = "palette"
    body = http.post("/generate", json={"brand_id": "a", "prompt": "a kayak"}).json()
    assert body["accepted"] is False
    assert body["image_path"] is None
    assert body["flagged_image_path"] is not None
    assert body["attempts"] == 3
    assert body["scores"]["passed"] is False
    assert body["c2pa"] is False


def test_max_attempts_is_honoured(client):
    http, _, _, scorer = client
    scorer.default = "palette"
    body = http.post("/generate", json={"brand_id": "a", "prompt": "x", "max_attempts": 1}).json()
    assert body["attempts"] == 1
    assert body["accepted"] is False


def test_the_fast_path_is_a_mode_the_caller_can_ask_for(client):
    http, _, pipe, _ = client
    body = http.post("/generate", json={"brand_id": "a", "prompt": "x", "mode": "lora_lcm"}).json()
    assert body["mode"] == "lora_lcm"
    assert body["accepted"] is True
    assert pipe.calls[-1]["num_inference_steps"] == 4


def test_the_same_seed_gives_the_same_request_back(client):
    http, _, _, _ = client
    first = http.post("/generate", json={"brand_id": "a", "prompt": "x", "seed": 99}).json()
    second = http.post("/generate", json={"brand_id": "a", "prompt": "x", "seed": 99}).json()
    assert first["request_id"] != second["request_id"]
    assert [a["seed"] for a in first["attempt_log"]] == [a["seed"] for a in second["attempt_log"]]


def test_a_request_without_a_seed_still_reports_the_one_it_used(client):
    http, _, _, _ = client
    body = http.post("/generate", json={"brand_id": "a", "prompt": "x"}).json()
    assert 0 <= body["seed"] <= 2**31 - 1
    assert body["attempt_log"][0]["seed"] == body["seed"]


def test_each_request_gets_its_own_directory(tmp_path, client):
    http, service, _, _ = client
    one = http.post("/generate", json={"brand_id": "a", "prompt": "x"}).json()
    two = http.post("/generate", json={"brand_id": "b", "prompt": "y"}).json()
    assert one["request_id"] != two["request_id"]
    for body in (one, two):
        directory = service.serve_dir / body["request_id"]
        assert (directory / "request.jsonl").exists()
        record = json.loads((directory / "request.jsonl").read_text())
        assert record["prompt"] == body["prompt"]
        assert record["trigger"] == service.kits[body["brand_id"]].trigger


def test_the_prompt_sent_carries_the_trigger_but_the_scored_prompt_does_not(client):
    """The trigger belongs to the pipeline call, not to the text CLIPScore sees."""
    http, service, pipe, _ = client
    body = http.post("/generate", json={"brand_id": "a", "prompt": "a kayak on a lake"}).json()
    trigger = service.kits["a"].trigger
    assert pipe.calls[-1]["prompt"][0].startswith(trigger)
    assert body["prompt"] == "a kayak on a lake"


# --------------------------------------------------------------------------- #
# refusals


def test_an_unknown_brand_is_a_404_that_says_what_is_available(client):
    http, _, _, _ = client
    response = http.post("/generate", json={"brand_id": "nope", "prompt": "x"})
    assert response.status_code == 404
    assert "['a', 'b']" in response.json()["detail"]


@pytest.mark.parametrize("payload", [
    {"brand_id": "a"},                                        # no prompt
    {"brand_id": "a", "prompt": ""},                          # empty prompt
    {"brand_id": "a", "prompt": "x", "mode": "base"},         # not a product mode
    {"brand_id": "a", "prompt": "x", "max_attempts": 0},
    {"brand_id": "a", "prompt": "x", "max_attempts": 99},
    {"brand_id": "a", "prompt": "x", "seed": -1},
    {"brand_id": "a", "prompt": "x", "maxattempts": 2},       # a typo must not be ignored
])
def test_a_malformed_request_is_rejected_before_the_gpu(client, payload):
    http, _, pipe, _ = client
    assert http.post("/generate", json=payload).status_code == 422
    assert pipe.calls == []


def test_an_over_long_prompt_is_rejected(client):
    http, _, _, _ = client
    response = http.post("/generate", json={"brand_id": "a", "prompt": "x" * 401})
    assert response.status_code == 422


def test_the_service_refuses_to_start_without_frozen_parameters(tmp_path, monkeypatch):
    """Uncalibrated, every image is undecided -- and undecided must never ship."""
    brands_dir, config_path = build_prompt_project(tmp_path, brands=("a",), slot_size=12)
    monkeypatch.setattr(A.EvaluatorParams, "load",
                        staticmethod(lambda path: (_ for _ in ()).throw(
                            NotCalibratedError("no params at results/evaluator_params.json."))))
    with pytest.raises(RuntimeError, match="make calibrate"):
        A.Service.load(config_path=config_path, brands_dir=brands_dir)


def test_the_service_refuses_to_start_with_no_brands(tmp_path):
    config = tmp_path / "default.yaml"
    config.write_text("brands: []\n")
    with pytest.raises(RuntimeError, match="no brands configured"):
        A.Service.load(config_path=config, brands_dir=tmp_path / "brands")


# --------------------------------------------------------------------------- #
# concurrency


def test_generation_is_serialized(tmp_path):
    """Two requests at once would race over which adapter is active."""
    service, _, _ = make_service(tmp_path)
    overlap = []
    inside = threading.Semaphore(0)
    real_lock = service.lock

    class WatchingLock:
        def __enter__(self):
            real_lock.acquire()
            overlap.append("in")
            return self

        def __exit__(self, *exc):
            overlap.append("out")
            real_lock.release()
            return False

    service.lock = WatchingLock()
    http = TestClient(A.create_app(service))
    threads = [threading.Thread(target=lambda: http.post(
        "/generate", json={"brand_id": "a", "prompt": "x"})) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    inside.release()
    assert overlap == ["in", "out"] * 3          # never two "in" in a row


# --------------------------------------------------------------------------- #
# provenance


def _signer(tmp_path):
    from brandforge.provenance.c2pa_sign import load_credentials, make_test_certificate

    cert, key = make_test_certificate(tmp_path / "certs", cert_name="api.pem", key_name="api.key")
    certs_pem, callback = load_credentials(cert, key)
    return A.Signer(certs_pem, callback, lora_dir=tmp_path / "runs")


def test_an_accepted_image_comes_back_signed_and_verified(tmp_path):
    pytest.importorskip("c2pa")
    pytest.importorskip("cryptography")
    service, _, _ = make_service(tmp_path, signer=_signer(tmp_path))
    http = TestClient(A.create_app(service))

    body = http.post("/generate", json={"brand_id": "a", "prompt": "a kayak"}).json()
    assert body["accepted"] is True
    assert body["c2pa"] is True
    assert body["signed_path"].endswith(".jpg")
    assert "development certificate" in body["c2pa_note"]

    from pathlib import Path

    from brandforge.provenance.c2pa_sign import read_manifest
    report = read_manifest(Path(body["signed_path"]))
    assertion = report.compliance
    assert assertion["brand"] == "a"
    assert assertion["seed"] == body["seed"]
    assert assertion["evaluator"]["passed"] is True
    assert report.signer_trusted is False


def test_health_says_when_a_signer_is_configured(tmp_path):
    pytest.importorskip("cryptography")
    service, _, _ = make_service(tmp_path, signer=_signer(tmp_path))
    http = TestClient(A.create_app(service))
    assert http.get("/health").json()["c2pa"] is True


def test_a_signing_failure_reports_itself_and_still_returns_the_image(tmp_path):
    """The generation succeeded; losing it over a credential problem helps nobody."""
    broken = A.Signer("not a certificate", lambda data: b"", lora_dir=tmp_path / "runs")
    service, _, _ = make_service(tmp_path, signer=broken)
    http = TestClient(A.create_app(service))
    body = http.post("/generate", json={"brand_id": "a", "prompt": "x"}).json()
    assert body["accepted"] is True
    assert body["image_path"] is not None
    assert body["c2pa"] is False
    assert body["c2pa_note"].startswith("signing failed")


def test_a_rejected_image_is_never_signed(tmp_path):
    pytest.importorskip("cryptography")
    service, _, scorer = make_service(tmp_path, signer=_signer(tmp_path))
    scorer.default = "safety"
    http = TestClient(A.create_app(service))
    body = http.post("/generate", json={"brand_id": "a", "prompt": "x"}).json()
    assert body["accepted"] is False
    assert body["c2pa"] is False
    assert body["signed_path"] is None
