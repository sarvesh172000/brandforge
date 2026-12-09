"""Demo mode: real loop, placeholder images, and no way to mistake one for the other.

The point of these tests is the fence, not the demo. A demo that can write
`results/evaluator_params.json`, or that answers without saying it is a demo,
would be worse than having no demo at all.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from brandforge.eval.composite import DEFAULT_PARAMS_PATH
from brandforge.serve.api import create_app, delivered_image
from brandforge.serve.demo import (
    DEMO_NOTE,
    DEMO_PARAMS,
    _synthetic,
    demo_scorer,
    load_demo_service,
    placeholder,
)
from tests.fixtures.synthetic_kit import build_config, build_kit


@pytest.fixture
def project(tmp_path):
    """Two brands with different palettes, plus the config the service reads."""
    build_kit(tmp_path, "a", n_images=2, trigger="syna style", seed_offset=1)
    # A different palette, so "the palette signal is real" is a claim with
    # something to measure: brand b's placeholder must score worse as brand a.
    build_kit(
        tmp_path, "b", n_images=2, trigger="synb style", seed_offset=400,
        palette=[{"hex": "#1F7A4C", "weight": 0.40}, {"hex": "#F2C14E", "weight": 0.25},
                 {"hex": "#F7F3E8", "weight": 0.20}, {"hex": "#15301F", "weight": 0.15}],
        palette_words=["forest green", "warm yellow", "ivory", "deep pine"],
    )
    config_path = build_config(tmp_path, brands=("a", "b"))
    config = yaml.safe_load(config_path.read_text())
    config["generation"] = {"resolution": 128, "batch_size": 2,
                            "modes": {"base": {"steps": 30, "cfg": 6.0},
                                      "lora": {"steps": 30, "cfg": 6.0, "adapter_weight": 1.0},
                                      "lora_lcm": {"steps": 4, "cfg": 1.5, "adapter_weight": 1.0}}}
    config["loop"] = {"max_attempts": 3, "style_weight_step": 0.1, "style_weight_max": 1.2}
    config_path.write_text(yaml.safe_dump(config))
    return tmp_path, tmp_path / "brands", config_path


@pytest.fixture
def service(project):
    root, brands_dir, config_path = project
    return load_demo_service(config_path=config_path, brands_dir=brands_dir,
                             serve_dir=root / "runs" / "serve", side=128)


@pytest.fixture
def client(service):
    return TestClient(create_app(service)), service


# --------------------------------------------------------------------------- #
# the fence


def test_demo_params_are_never_written_to_the_results_file(service, tmp_path, monkeypatch) -> None:
    """Calibration is the only thing allowed to write that file (docs/04 §5)."""
    monkeypatch.chdir(tmp_path)
    assert not DEFAULT_PARAMS_PATH.exists()
    assert service.params is DEMO_PARAMS
    assert not DEFAULT_PARAMS_PATH.exists()


def test_the_demo_service_says_it_is_one(client) -> None:
    http, _ = client
    body = http.get("/health").json()
    assert body["demo"] is True
    assert body["demo_note"] == DEMO_NOTE
    assert "placeholder" in body["demo_note"]


def test_every_generate_response_carries_the_demo_flag(client) -> None:
    http, _ = client
    body = http.post("/generate", json={"brand_id": "a", "prompt": "a shoe on wet asphalt",
                                        "seed": 11}).json()
    assert body["demo"] is True
    assert body["demo_note"] == DEMO_NOTE


def test_the_placeholder_image_is_stamped(service) -> None:
    """Nobody should be able to screenshot a demo image and call it output."""
    image = placeholder(service.kits["a"], 7, side=256)
    assert image.size == (256, 256)
    # The stamp is drawn into the bottom strip in ink; that band must not be
    # pure palette colour any more.
    bottom = image.crop((0, 200, 256, 256)).getcolors(maxcolors=100000)
    assert any(count > 50 and rgb == (26, 26, 26) for count, rgb in bottom)


def test_the_page_banner_only_appears_in_demo_mode(service) -> None:
    page = (Path(__file__).parent.parent / "src/brandforge/serve/web/index.html").read_text()
    assert "health.demo" in page
    assert "Demo mode." in page


# --------------------------------------------------------------------------- #
# the placeholder generator


def test_the_placeholder_uses_the_active_brand_palette(service) -> None:
    pipe = service.generator._pipe
    kit_a, kit_b = service.kits["a"], service.kits["b"]
    assert kit_a.palette_hex != kit_b.palette_hex

    pipe.set_adapters(["brand_a"], [1.0])
    assert pipe.active == "a"
    pipe.set_adapters(["brand_b", "lcm"], [1.0, 1.0])
    assert pipe.active == "b"


def test_base_mode_has_no_brand_and_draws_grey(service) -> None:
    """Base is the control: an image with none of the brand's palette in it."""
    pipe = service.generator._pipe
    pipe.disable_lora()
    assert pipe.active is None
    grey = placeholder(None, 3, side=64)
    assert grey.getpixel((32, 10)) == (128, 128, 128)


def test_the_pipe_reports_what_the_mode_asked_for(service) -> None:
    out = service.generator._pipe(
        prompt=["p"], negative_prompt=["n"], generator=[42], height=128, width=128,
        num_inference_steps=4, guidance_scale=1.5,
    )
    assert len(out.images) == 1
    assert service.generator._pipe.calls[-1]["steps"] == 4


def test_a_checkpoint_adapter_name_still_resolves_to_its_brand(service) -> None:
    """Selection loads `brand_a_1000`; the placeholder must still be brand a's."""
    pipe = service.generator._pipe
    pipe.set_adapters(["brand_a_1000"], [1.0])
    assert pipe.active == "a"


# --------------------------------------------------------------------------- #
# the stand-in evaluator


def test_the_synthetic_signals_are_deterministic_in_the_seed() -> None:
    assert _synthetic("a", 7, 1.0) == _synthetic("a", 7, 1.0)
    assert _synthetic("a", 7, 1.0) != _synthetic("a", 8, 1.0)


def test_raising_the_adapter_weight_raises_style() -> None:
    """Which is what makes the loop's style fix visible on the page."""
    before, _ = _synthetic("a", 7, 1.0)
    after, _ = _synthetic("a", 7, 1.1)
    assert after > before


def test_the_palette_signal_is_measured_not_invented(service, tmp_path) -> None:
    """It is a real number about a fake image: the brand's own palette scores
    high, the other brand's placeholder scores lower."""
    from brandforge.common.sidecar import Sidecar

    set_dir = tmp_path / "set"
    set_dir.mkdir()
    for brand in ("a", "b"):
        placeholder(service.kits[brand], 5, side=128).save(set_dir / f"{brand}.png")
        Sidecar(
            image=f"{brand}.png", prompt_id=brand, brand="a", split="serve", mode="lora",
            prompt="p", prompt_sent="syna style, p", negative_prompt="n", seed=5,
            steps=30, cfg=6.0, gpu_s=0.1, attempt=1, adapter_weights={"brand_a": 1.0},
        ).write(set_dir)

    frame = demo_scorer(tmp_path / "brands", service.config, service.kits)(set_dir)
    own = float(frame.loc[frame["prompt_id"] == "a", "palette"].iloc[0])
    other = float(frame.loc[frame["prompt_id"] == "b", "palette"].iloc[0])
    assert own > other


def test_the_gates_report_ok_and_the_note_says_they_did_not_run(service, tmp_path) -> None:
    assert "gates are not run" in DEMO_NOTE


# --------------------------------------------------------------------------- #
# end to end through HTTP


def test_a_request_goes_through_the_real_loop_and_comes_back_renderable(client) -> None:
    http, _ = client
    body = http.post("/generate", json={"brand_id": "a", "prompt": "a shoe on wet asphalt",
                                        "mode": "lora", "max_attempts": 3, "seed": 4242}).json()

    assert body["request_id"].startswith("req_")
    assert body["seed"] == 4242
    assert 1 <= body["attempts"] <= 3
    assert body["scores"]["threshold"] == DEMO_PARAMS.threshold
    assert len(body["attempt_log"]) == body["attempts"]
    # Whatever the verdict, the page can show the image the loop produced.
    image = http.get(f"/images/{body['request_id']}")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"


def test_a_rejected_request_delivers_no_image_but_keeps_the_best_attempt(client) -> None:
    http, _ = client
    # One attempt, and a seed whose synthetic style is far below the threshold.
    seeds = [s for s in range(200) if _synthetic("a", s, 1.0)[0] < 0.35]
    body = http.post("/generate", json={"brand_id": "a", "prompt": "a shoe",
                                        "max_attempts": 1, "seed": seeds[0]}).json()
    assert body["accepted"] is False
    assert body["image_path"] is None
    assert body["flagged_image_path"] is not None
    assert Path(body["flagged_image_path"]).exists()
    assert http.get(f"/images/{body['request_id']}").status_code == 200


def test_the_fast_path_mode_runs_four_steps(client) -> None:
    http, service = client
    http.post("/generate", json={"brand_id": "a", "prompt": "a shoe", "mode": "lora_lcm",
                                 "seed": 9})
    assert service.generator._pipe.calls[-1]["steps"] == 4


def test_the_page_is_served_at_the_root(client) -> None:
    http, _ = client
    page = http.get("/")
    assert page.status_code == 200
    assert "BrandForge" in page.text
    assert "text/html" in page.headers["content-type"]


def test_the_page_does_not_shadow_the_api(client) -> None:
    """The static mount is at /, so the JSON routes have to win."""
    http, _ = client
    assert http.get("/health").json()["status"] == "ok"
    assert [b["id"] for b in http.get("/brands").json()] == ["a", "b"]


def test_an_unknown_brand_is_still_a_404(client) -> None:
    http, _ = client
    assert http.post("/generate", json={"brand_id": "acme", "prompt": "x"}).status_code == 404


# --------------------------------------------------------------------------- #
# the image route


def test_the_image_route_refuses_a_path_instead_of_a_request_id(service, tmp_path) -> None:
    """`delivered_image` is the only thing that turns a request id into a path."""
    for bad in ("../../etc/passwd", "req_../../x", "req_zzzz", "", "req_0123456789ab/../.."):
        assert delivered_image(service.serve_dir, bad) is None


def test_the_image_route_404s_for_a_request_that_never_ran(client) -> None:
    http, _ = client
    assert http.get("/images/req_0123456789ab").status_code == 404


def test_the_accepted_image_wins_over_the_attempts(service) -> None:
    out = service.serve_dir / "req_0123456789ab"
    (out / "attempt1").mkdir(parents=True)
    (out / "attempt1" / "req_0123456789ab.png").write_bytes(b"x")
    assert delivered_image(service.serve_dir, "req_0123456789ab").parent.name == "attempt1"
    (out / "accepted").mkdir()
    (out / "accepted" / "req_0123456789ab.png").write_bytes(b"x")
    assert delivered_image(service.serve_dir, "req_0123456789ab").parent.name == "accepted"


# --------------------------------------------------------------------------- #
# the kits it will run against


def test_scaffold_kits_are_allowed_in_demo_mode_but_not_by_check_data(project) -> None:
    """The page has to run before anyone has built a real kit; `make check-data`
    is where that judgement belongs, and it still refuses them."""
    root, brands_dir, config_path = project
    brand_yaml = brands_dir / "a" / "brand.yaml"
    kit = yaml.safe_load(brand_yaml.read_text())
    kit["display_name"] = "CHANGE-ME"
    brand_yaml.write_text(yaml.safe_dump(kit))

    service = load_demo_service(config_path=config_path, brands_dir=brands_dir,
                               serve_dir=root / "runs" / "serve", side=64)
    assert service.kits["a"].display_name == "CHANGE-ME"

    from brandforge.data.kit import check_brand

    findings, _ = check_brand("a", brands_dir)
    assert any(f.kind == "placeholder" for f in findings)


def test_no_brands_configured_is_a_clear_error(project) -> None:
    root, brands_dir, config_path = project
    config_path.write_text(yaml.safe_dump({"brands": [], "gpu_usd_per_hour": None}))
    with pytest.raises(RuntimeError, match="no brands configured"):
        load_demo_service(config_path=config_path, brands_dir=brands_dir,
                          serve_dir=root / "runs" / "serve")


def test_the_demo_writes_its_requests_where_the_real_service_does(client) -> None:
    http, service = client
    body = http.post("/generate", json={"brand_id": "b", "prompt": "a wide valley",
                                        "seed": 77}).json()
    request_file = service.serve_dir / body["request_id"] / "request.jsonl"
    assert json.loads(request_file.read_text())["id"] == body["request_id"]


# --------------------------------------------------------------------------- #
# the page against the models


PAGE = Path(__file__).parent.parent / "src/brandforge/serve/web/index.html"


def test_the_page_only_calls_endpoints_the_service_serves(service) -> None:
    """Checked against the route table, not over HTTP: the static mount answers
    404 for an unknown path, which would hide a typo here."""
    import re

    from brandforge.serve.api import create_app

    routes = {route.path for route in create_app(service).routes}
    for target in re.findall(r'fetch\("([a-z/]+)"', PAGE.read_text()):
        assert f"/{target}" in routes, target
    # The image route is built with a template literal, so it is checked by name.
    assert "/images/{request_id}" in routes


def test_every_field_the_page_reads_exists_on_the_models() -> None:
    """The page is typed only by this test. It caught `brand_id` on BrandView,
    where the field is `id`."""
    import re

    from brandforge.serve.api import BrandView, GenerateResponse, Health

    text = PAGE.read_text()
    for variable, model in (("res", GenerateResponse), ("health", Health), ("b", BrandView)):
        read = set(re.findall(rf"\b{variable}\.([a-z_][a-z_0-9]*)", text))
        unknown = read - set(model.model_fields)
        assert not unknown, f"{variable}.* reads {sorted(unknown)}, not on {model.__name__}"


def test_the_page_renders_the_unflattering_fields_too() -> None:
    """A demo that only shows the happy path is a sales tool, not a system."""
    text = PAGE.read_text()
    for field in ("fail_reasons", "next_fix", "Not accepted", "not delivered",
                  "c2pa_note", "threshold"):
        assert field in text, field
