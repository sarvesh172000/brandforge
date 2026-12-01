"""T12: C2PA Content Credentials on delivered images (docs/02 §3.9).

Split in two. The manifest payload and the comparison against the loop's log
are pure and run everywhere. The signing round trip is real -- a certificate is
generated, a file is signed, read back and deliberately tampered with -- and
skips where `c2pa` or `cryptography` are not installed.

The claim under test is narrow on purpose: the credential is intact, it is
bound to these pixels, and it says exactly what the loop's own log says. Not
that anyone trusts the signer; with development certificates nobody does, and
`signer_trusted` records that.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from brandforge.loop.regenerate import ATTEMPTS_LOG, AttemptRecord, append_log
from brandforge.provenance.c2pa_sign import (
    ACTIONS_LABEL,
    ASSERTION_LABEL,
    CLAIM_GENERATOR,
    TRAINED_ALGORITHMIC_MEDIA,
    ManifestReport,
    _assertions_by_label,
    accepted_records,
    actions_ok,
    build_manifest,
    compliance_assertion,
    file_sha256,
    load_credentials,
    lora_sha256,
    main,
    make_test_certificate,
    read_manifest,
    sign_brand,
    to_jpeg,
    verify,
    verify_against_log,
)
from tests.fixtures.synthetic_kit import photo_like

BRAND = "a"


def _record(prompt_id: str = "test_a_0000", **kw) -> AttemptRecord:
    base = {
        "prompt_id": prompt_id, "brand": BRAND, "attempt": 2, "seed": 4242,
        "adapter_weight": 1.1, "prompt": "a shoe on a rock, wide shot, hard light",
        "prompt_extra": "slate blue, bone", "prompt_sent": "syn style, a shoe on a rock",
        "negative_prompt": "text, watermark", "image": "attempt2/test_a_0000_a2.png",
        "gpu_s": 3.5, "eval_s": 0.4, "palette": 0.61, "style": 0.58, "clipscore": 22.5,
        "clipscore_norm": 1.125, "composite": 0.93, "text_ok": True, "safe_ok": True,
        "passed": True, "fail_reasons": [], "next_fix": "",
    }
    return AttemptRecord(**{**base, **kw})


def _loop(tmp_path: Path, records: list[AttemptRecord]) -> Path:
    """A loop output directory: an attempts log plus the accepted images."""
    loop_dir = tmp_path / "runs" / "loop"
    out = loop_dir / f"test_{BRAND}"
    accepted = out / "accepted"
    accepted.mkdir(parents=True, exist_ok=True)
    append_log(out / ATTEMPTS_LOG, records)
    for index, record in enumerate(records):
        if record.passed:
            photo_like(index, 128).save(accepted / f"{record.prompt_id}.png")
    return loop_dir


# --------------------------------------------------------------------------- #
# the manifest payload


def test_the_assertion_carries_what_the_loop_decided() -> None:
    assertion = compliance_assertion(
        _record(), base_model="stabilityai/stable-diffusion-xl-base-1.0",
        lora_hash="abc123", threshold=0.5,
    )

    assert assertion["brand"] == "a"
    assert assertion["attempt"] == 2
    assert assertion["seed"] == 4242
    assert assertion["adapter_weight"] == 1.1
    assert assertion["lora_sha256"] == "abc123"
    assert assertion["evaluator"]["composite"] == pytest.approx(0.93)
    assert assertion["evaluator"]["threshold"] == 0.5
    assert assertion["evaluator"]["passed"] is True


def test_an_untrained_brand_gets_a_null_hash_not_a_placeholder(tmp_path) -> None:
    """The assertion says what was used; an invented hash is worse than none."""
    assert lora_sha256("a", tmp_path) is None

    (tmp_path / "lora_a").mkdir()
    (tmp_path / "lora_a" / "adapter.safetensors").write_bytes(b"weights")
    assert lora_sha256("a", tmp_path) == file_sha256(tmp_path / "lora_a" / "adapter.safetensors")


def test_the_manifest_names_the_iptc_source_type() -> None:
    """A vaguer word here would make the whole manifest decorative."""
    manifest = build_manifest("x.jpg", {"brand": "a"})

    actions = next(a for a in manifest["assertions"] if a["label"] == ACTIONS_LABEL)
    action = actions["data"]["actions"][0]
    assert action["action"] == "c2pa.created"
    assert action["digitalSourceType"] == TRAINED_ALGORITHMIC_MEDIA
    assert manifest["claim_generator_info"][0]["name"] == CLAIM_GENERATOR
    assert manifest["format"] == "image/jpeg"
    assert [a["label"] for a in manifest["assertions"]][1] == ASSERTION_LABEL


def test_a_versioned_label_is_found_under_its_base_name() -> None:
    """A reader hands back `c2pa.actions.v2` for an assertion written as
    `c2pa.actions`, so an exact-match lookup would quietly find nothing."""
    found = _assertions_by_label(
        {"assertions": [{"label": "c2pa.actions.v2", "data": {"actions": []}}]}
    )

    assert "c2pa.actions" in found and "c2pa.actions.v2" in found


# --------------------------------------------------------------------------- #
# comparison against the log


def _report(**kw) -> ManifestReport:
    assertion = compliance_assertion(_record(), lora_hash="abc123")
    base = {
        "path": Path("x.jpg"), "present": True, "validation_state": "Valid",
        "signer_trusted": False,
        "assertions": {
            ACTIONS_LABEL: {"actions": [{"action": "c2pa.created",
                                         "digitalSourceType": TRAINED_ALGORITHMIC_MEDIA}]},
            ASSERTION_LABEL: assertion,
        },
    }
    return ManifestReport(**{**base, **kw})


def test_a_manifest_matching_the_log_has_no_problems() -> None:
    expected = compliance_assertion(_record(), lora_hash="abc123")

    assert verify_against_log(_report(), expected) == []


def test_a_changed_attempt_number_is_caught() -> None:
    expected = compliance_assertion(_record(attempt=3), lora_hash="abc123")

    problems = verify_against_log(_report(), expected)

    assert problems == ["attempt: manifest 2, log 3"]


def test_a_changed_score_inside_the_evaluator_block_is_caught() -> None:
    expected = compliance_assertion(_record(composite=0.11), lora_hash="abc123")

    problems = verify_against_log(_report(), expected)

    assert len(problems) == 1
    assert problems[0].startswith("evaluator.composite:")


def test_a_missing_manifest_is_the_only_problem_reported() -> None:
    report = ManifestReport(Path("x.jpg"), present=False, error="ManifestNotFound: none")

    assert verify_against_log(report, {}) == ["no manifest: ManifestNotFound: none"]


def test_a_non_valid_state_is_a_problem() -> None:
    expected = compliance_assertion(_record(), lora_hash="abc123")

    problems = verify_against_log(_report(validation_state="Invalid"), expected)

    assert "validation state Invalid" in problems


def test_a_manifest_without_the_created_action_is_a_problem() -> None:
    report = _report(assertions={ASSERTION_LABEL: compliance_assertion(_record(),
                                                                      lora_hash="abc123")})

    problems = verify_against_log(report, compliance_assertion(_record(), lora_hash="abc123"))

    assert any("trainedAlgorithmicMedia" in p for p in problems)
    assert actions_ok(report) is False


def test_a_manifest_without_the_compliance_assertion_is_a_problem() -> None:
    report = _report(assertions={ACTIONS_LABEL: {"actions": [
        {"action": "c2pa.created", "digitalSourceType": TRAINED_ALGORITHMIC_MEDIA}]}})

    assert f"no {ASSERTION_LABEL} assertion" in verify_against_log(report, {"brand": "a"})


# --------------------------------------------------------------------------- #
# what gets signed


def test_the_accepted_attempt_is_the_one_signed(tmp_path) -> None:
    loop_dir = _loop(tmp_path, [
        _record("test_a_0000", attempt=1, passed=False, fail_reasons=["palette"]),
        _record("test_a_0000", attempt=2, passed=True),
        _record("test_a_0001", attempt=1, passed=True),
    ])

    accepted = accepted_records(BRAND, loop_dir)

    assert sorted(accepted) == ["test_a_0000", "test_a_0001"]
    assert accepted["test_a_0000"].attempt == 2


def test_a_missing_loop_run_points_at_make_loop(tmp_path) -> None:
    with pytest.raises(ValueError, match="make loop"):
        accepted_records(BRAND, tmp_path / "nothing")


def test_delivered_images_are_converted_to_jpeg(tmp_path) -> None:
    """docs/02 §3.9 signs the JPEG that ships, not the intermediate PNG."""
    from PIL import Image

    source = tmp_path / "x.png"
    photo_like(1, 128).save(source)

    out = to_jpeg(source, tmp_path / "x.jpg")

    with Image.open(out) as image:
        assert image.format == "JPEG"
        assert image.size == (128, 128)


def test_missing_credentials_name_both_ways_to_get_them(tmp_path) -> None:
    pytest.importorskip("cryptography")

    with pytest.raises(ValueError, match="--make-test-cert"):
        load_credentials(tmp_path / "none.pem", tmp_path / "none.key")


# --------------------------------------------------------------------------- #
# the real round trip


@pytest.fixture
def credentials(tmp_path):
    pytest.importorskip("cryptography")
    cert, key = make_test_certificate(tmp_path / "certs")
    return load_credentials(cert, key)


def test_the_development_certificate_is_a_chain_not_a_lone_signer(tmp_path) -> None:
    """C2PA's certificate profile rejects a single self-signed signer, which is
    the first thing that goes wrong generating credentials by hand."""
    pytest.importorskip("cryptography")
    from cryptography import x509

    cert, key = make_test_certificate(tmp_path / "certs")
    chain = x509.load_pem_x509_certificates(cert.read_bytes())

    assert len(chain) == 2
    leaf, root = chain
    assert leaf.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is False
    assert root.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is True
    assert leaf.issuer == root.subject
    assert key.read_text().startswith("-----BEGIN PRIVATE KEY-----")


def test_signing_round_trips_through_a_real_reader(tmp_path, credentials) -> None:
    pytest.importorskip("c2pa")
    certs_pem, sign_callback = credentials
    loop_dir = _loop(tmp_path, [_record("test_a_0000", attempt=2, passed=True)])

    signed = sign_brand(
        BRAND, certs_pem=certs_pem, sign_callback=sign_callback,
        loop_dir=loop_dir, out_dir=tmp_path / "signed",
        config={"models": {"sdxl": "stabilityai/stable-diffusion-xl-base-1.0"}},
        threshold=0.5,
    )

    assert len(signed) == 1
    assert signed[0].signed.exists() and signed[0].signed.suffix == ".jpg"
    assert not list((tmp_path / "signed" / "test_a").glob("*.unsigned.jpg"))

    report = read_manifest(signed[0].signed)
    assert report.present
    assert actions_ok(report)
    assert report.compliance["prompt_id"] == "test_a_0000"
    assert report.compliance["attempt"] == 2
    assert report.compliance["base_model"] == "stabilityai/stable-diffusion-xl-base-1.0"
    assert verify_against_log(report, signed[0].expected) == []


def test_the_signer_is_reported_as_untrusted(tmp_path, credentials) -> None:
    """The state can read "Valid" while the credential is untrusted, so the
    trust question is read from the validation results, not the state."""
    pytest.importorskip("c2pa")
    certs_pem, sign_callback = credentials
    loop_dir = _loop(tmp_path, [_record("test_a_0000", passed=True)])

    signed = sign_brand(BRAND, certs_pem=certs_pem, sign_callback=sign_callback,
                        loop_dir=loop_dir, out_dir=tmp_path / "signed")
    report = read_manifest(signed[0].signed)

    assert report.signer_trusted is False
    assert verify(signed, scratch_dir=tmp_path)["signer_trusted"] is False


def test_the_signature_is_bound_to_the_pixels(tmp_path, credentials) -> None:
    """The one claim C2PA genuinely supports: edit the file, the reader notices."""
    pytest.importorskip("c2pa")
    certs_pem, sign_callback = credentials
    loop_dir = _loop(tmp_path, [_record("test_a_0000", passed=True)])

    signed = sign_brand(BRAND, certs_pem=certs_pem, sign_callback=sign_callback,
                        loop_dir=loop_dir, out_dir=tmp_path / "signed")

    assert verify(signed, scratch_dir=tmp_path)["tamper_detected"] is True


def test_an_unsigned_file_has_no_manifest(tmp_path) -> None:
    pytest.importorskip("c2pa")
    source = tmp_path / "plain.jpg"
    photo_like(3, 128).convert("RGB").save(source, "JPEG", quality=95)

    report = read_manifest(source)

    assert report.present is False
    assert "ManifestNotFound" in (report.error or "")


def test_coverage_counts_the_files_whose_manifest_matches_the_log(tmp_path, credentials) -> None:
    pytest.importorskip("c2pa")
    certs_pem, sign_callback = credentials
    loop_dir = _loop(tmp_path, [
        _record(f"test_a_{i:04d}", attempt=1 + i % 3, passed=True) for i in range(4)
    ])

    signed = sign_brand(BRAND, certs_pem=certs_pem, sign_callback=sign_callback,
                        loop_dir=loop_dir, out_dir=tmp_path / "signed")
    metrics = verify(signed, scratch_dir=tmp_path)

    assert metrics["n_delivered"] == metrics["n_verified"] == 4
    assert metrics["coverage"] == 1.0
    assert metrics["coverage_ci"]["successes"] == 4
    assert metrics["failures"] == []
    assert metrics["digital_source_type"] == TRAINED_ALGORITHMIC_MEDIA


def test_a_manifest_that_disagrees_with_the_log_fails_verification(
    tmp_path, credentials
) -> None:
    """The check that makes the credential an audit trail rather than a sticker."""
    pytest.importorskip("c2pa")
    certs_pem, sign_callback = credentials
    loop_dir = _loop(tmp_path, [_record("test_a_0000", attempt=2, passed=True)])

    signed = sign_brand(BRAND, certs_pem=certs_pem, sign_callback=sign_callback,
                        loop_dir=loop_dir, out_dir=tmp_path / "signed")
    tampered_log = [
        replace(item, expected={**item.expected, "attempt": 99}) for item in signed
    ]

    metrics = verify(tampered_log, scratch_dir=tmp_path)

    assert metrics["coverage"] == 0.0
    assert metrics["failures"][0]["problems"] == ["attempt: manifest 2, log 99"]


def test_a_delivered_image_missing_from_disk_is_refused(tmp_path, credentials) -> None:
    pytest.importorskip("c2pa")
    certs_pem, sign_callback = credentials
    loop_dir = _loop(tmp_path, [_record("test_a_0000", passed=True)])
    (loop_dir / "test_a" / "accepted" / "test_a_0000.png").unlink()

    with pytest.raises(ValueError, match="although the log says"):
        sign_brand(BRAND, certs_pem=certs_pem, sign_callback=sign_callback,
                   loop_dir=loop_dir, out_dir=tmp_path / "signed")


def test_verify_refuses_an_empty_run() -> None:
    with pytest.raises(ValueError, match="make loop"):
        verify([])


# --------------------------------------------------------------------------- #
# CLI


def _config(tmp_path: Path) -> Path:
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "brands": [BRAND],
        "models": {"sdxl": "stabilityai/stable-diffusion-xl-base-1.0"},
    }))
    return path


def test_main_makes_development_credentials_and_says_what_they_are(tmp_path, capsys) -> None:
    pytest.importorskip("cryptography")

    assert main([
        "--make-test-cert", "--certs", str(tmp_path / "certs" / "es256_certs.pem"),
        "--key", str(tmp_path / "certs" / "es256_private.key"),
    ]) == 0

    out = capsys.readouterr().out
    assert "untrusted" in out and "Never use them for anything real" in out
    assert (tmp_path / "certs" / "es256_certs.pem").exists()


def test_main_signs_verifies_and_writes_the_result(tmp_path, capsys) -> None:
    pytest.importorskip("c2pa")
    pytest.importorskip("cryptography")
    cert, key = make_test_certificate(tmp_path / "certs")
    loop_dir = _loop(tmp_path, [_record(f"test_a_{i:04d}", passed=True) for i in range(3)])

    code = main([
        "--all", "--config", str(_config(tmp_path)), "--certs", str(cert), "--key", str(key),
        "--loop-dir", str(loop_dir), "--out", str(tmp_path / "signed"),
        "--lora-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
    ])

    assert code == 0
    metrics = json.loads((tmp_path / "results" / "c2pa.json").read_text())["metrics"]
    assert metrics["coverage"] == 1.0
    assert metrics["signer_trusted"] is False
    assert metrics["tamper_detected"] is True
    assert "coverage 100.0%" in capsys.readouterr().out


def test_the_resume_placeholder_resolves(tmp_path, credentials) -> None:
    """docs/07 §1 reads `c2pa` -> `metrics.coverage`."""
    pytest.importorskip("c2pa")
    certs_pem, sign_callback = credentials
    loop_dir = _loop(tmp_path, [_record("test_a_0000", passed=True)])
    signed = sign_brand(BRAND, certs_pem=certs_pem, sign_callback=sign_callback,
                        loop_dir=loop_dir, out_dir=tmp_path / "signed")

    assert isinstance(verify(signed, scratch_dir=tmp_path)["coverage"], float)


def test_main_needs_a_brand(tmp_path) -> None:
    with pytest.raises(SystemExit):
        main(["--config", str(_config(tmp_path))])


def test_main_reports_missing_credentials(tmp_path, capsys) -> None:
    assert main([
        "--all", "--config", str(_config(tmp_path)),
        "--certs", str(tmp_path / "none.pem"), "--key", str(tmp_path / "none.key"),
    ]) == 1
    assert "--make-test-cert" in capsys.readouterr().err
