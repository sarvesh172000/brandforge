"""Sign delivered images with C2PA Content Credentials, and read them back (T12).

Every image the loop delivered gets a manifest carrying three things: that it
was made by a trained algorithmic model (the IPTC `digitalSourceType` term, not
a euphemism), which brand LoRA produced it, and the evaluator scores and
attempt number that let it through. The last part is a custom assertion,
`com.brandforge.compliance`, and the point of it is that the audit trail
travels *with the file* instead of in a sidecar that anyone can drop.

**What this proves and what it does not.** The signature binds the manifest to
the pixels, so any later edit is detectable -- `verify()` deliberately tampers
with a copy and checks that the reader notices. It does **not** make the
content true, and with the development certificates here it does not make the
signer trusted: the chain is self-made, every reader will report
`signingCredential.untrusted`, and `c2pa.json` records `signer_trusted: false`
rather than letting a green-looking validation state imply otherwise.

Read that last point carefully if you are reading the results file: on this
version of c2pa-python the overall `validation_state` can say "Valid" while the
validation *results* carry an untrusted-credential failure. "Valid" there means
the manifest is internally consistent and the pixels are unmodified. It does
not mean anyone should trust who signed it. The check this project makes is
"manifest present, unmodified, and the compliance assertion matches the loop's
own log" -- never "trusted".
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from brandforge.common.manifest import write_result
from brandforge.common.stats import wilson_ci
from brandforge.data.kit import CONFIG_PATH, load_config
from brandforge.loop.regenerate import ACCEPTED_DIR, ATTEMPTS_LOG, LOOP_DIR, AttemptRecord, read_log

CERTS_DIR = Path("certs")
CERT_PATH = CERTS_DIR / "es256_certs.pem"
KEY_PATH = CERTS_DIR / "es256_private.key"
SIGNED_DIR = Path("runs/signed")
RESULTS_DIR = Path("results")
LORA_DIR = Path("runs")

ASSERTION_LABEL = "com.brandforge.compliance"
ACTIONS_LABEL = "c2pa.actions"
#: The IPTC term for generative-AI output. Naming it exactly is the point of
#: the actions assertion; a vaguer word would make the manifest decorative.
TRAINED_ALGORITHMIC_MEDIA = (
    "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
)
JPEG_QUALITY = 95                       # docs/02 §3.9
CLAIM_GENERATOR = "brandforge"


# --------------------------------------------------------------------------- #
# development credentials


def make_test_certificate(
    out_dir: Path = CERTS_DIR,
    *,
    cert_name: str = CERT_PATH.name,
    key_name: str = KEY_PATH.name,
    not_before: datetime.datetime | None = None,
    days: int = 3650,
) -> tuple[Path, Path]:
    """Generate a throwaway ES256 chain for development signing. Offline.

    docs/03 §5 suggests copying the c2pa-python repository's test fixtures;
    this does the same job without a clone or a network, which matters because
    nothing else in this project needs either at signing time.

    It is a **chain**, leaf first, not a single certificate: C2PA's certificate
    profile rejects a lone self-signed signer, which is the first thing that
    goes wrong if you generate credentials by hand.

    These are development credentials with a self-made root. Nothing signed
    with them is trusted by anyone, and that is the intended state -- a real
    deployment uses a certificate from a CA on the C2PA trust list.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    start = not_before or datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)
    end = start + datetime.timedelta(days=days)

    def key_usage(*, sign_certs: bool) -> x509.KeyUsage:
        return x509.KeyUsage(
            digital_signature=True, content_commitment=False, key_encipherment=False,
            data_encipherment=False, key_agreement=False, key_cert_sign=sign_certs,
            crl_sign=sign_certs, encipher_only=False, decipher_only=False,
        )

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "BrandForge development root (untrusted)"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "BrandForge"),
    ])
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start).not_valid_after(end)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(key_usage(sign_certs=True), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    key = ec.generate_private_key(ec.SECP256R1())
    leaf = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, "BrandForge development signer (untrusted)"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "BrandForge"),
        ]))
        .issuer_name(ca_name).public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start).not_valid_after(end)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(key_usage(sign_certs=False), critical=True)
        # C2PA requires an end-entity EKU; emailProtection is one of the allowed set.
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_path = out_dir / cert_name
    key_path = out_dir / key_name
    cert_path.write_bytes(
        leaf.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(serialization.Encoding.PEM)
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


def load_credentials(
    cert_path: Path = CERT_PATH, key_path: Path = KEY_PATH
) -> tuple[str, Callable[[bytes], bytes]]:
    """The certificate chain as PEM text, and a callback that signs with its key."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    cert_path, key_path = Path(cert_path), Path(key_path)
    missing = [str(p) for p in (cert_path, key_path) if not p.exists()]
    if missing:
        raise ValueError(
            f"no signing credentials at {missing}. Generate development ones with "
            "`python -m brandforge.provenance.c2pa_sign --make-test-cert`, or follow "
            "docs/03 §5 to copy the c2pa-python test fixtures."
        )
    key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)

    def sign_callback(data: bytes) -> bytes:
        return key.sign(data, ec.ECDSA(hashes.SHA256()))

    return cert_path.read_text(), sign_callback


# --------------------------------------------------------------------------- #
# the manifest


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lora_sha256(brand: str, lora_dir: Path = LORA_DIR) -> str | None:
    """Hash of the brand's trained adapter, or None when it is not on disk.

    None rather than a placeholder: the assertion says what was used, and an
    invented hash would be worse than an absent one.
    """
    directory = Path(lora_dir) / f"lora_{brand}"
    if not directory.is_dir():
        return None
    weights = sorted(directory.glob("*.safetensors"))
    return file_sha256(weights[0]) if weights else None


def compliance_assertion(
    record: AttemptRecord,
    *,
    base_model: str | None = None,
    lora_hash: str | None = None,
    threshold: float | None = None,
) -> dict:
    """The `com.brandforge.compliance` payload for one delivered image."""
    return {
        "brand": record.brand,
        "prompt_id": record.prompt_id,
        "attempt": record.attempt,
        "seed": record.seed,
        "adapter_weight": record.adapter_weight,
        "base_model": base_model,
        "lora_sha256": lora_hash,
        "evaluator": {
            "palette": round(record.palette, 6),
            "style": round(record.style, 6),
            "clipscore": round(record.clipscore, 6),
            "clipscore_norm": round(record.clipscore_norm, 6),
            "composite": round(record.composite, 6),
            "threshold": threshold,
            "text_ok": record.text_ok,
            "safe_ok": record.safe_ok,
            "passed": record.passed,
        },
    }


def build_manifest(title: str, assertion: dict, *, version: str = "0.1.0") -> dict:
    """A C2PA manifest for a generated image (docs/06 §7)."""
    return {
        "claim_generator_info": [{"name": CLAIM_GENERATOR, "version": version}],
        "format": "image/jpeg",
        "title": title,
        "ingredients": [],
        "assertions": [
            {
                "label": ACTIONS_LABEL,
                "data": {
                    "actions": [
                        {
                            "action": "c2pa.created",
                            "digitalSourceType": TRAINED_ALGORITHMIC_MEDIA,
                        }
                    ]
                },
            },
            {"label": ASSERTION_LABEL, "data": assertion},
        ],
    }


def to_jpeg(src: Path, dst: Path, quality: int = JPEG_QUALITY) -> Path:
    """Delivered images are PNG; C2PA is applied to the JPEG that ships."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as image:
        image.convert("RGB").save(dst, "JPEG", quality=quality)
    return dst


# --------------------------------------------------------------------------- #
# signing and reading


def sign_file(
    manifest: dict,
    src: Path,
    dst: Path,
    certs_pem: str,
    sign_callback: Callable[[bytes], bytes],
    *,
    tsa_url: str | None = None,
) -> Path:
    """Embed a signed manifest. `tsa_url=None` keeps signing offline."""
    import c2pa

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    with c2pa.Builder(json.dumps(manifest)) as builder, c2pa.Signer.from_callback(
        sign_callback, c2pa.C2paSigningAlg.ES256, certs_pem, tsa_url
    ) as signer:
        builder.sign_file(str(src), str(dst), signer)
    return dst


@dataclass(frozen=True)
class ManifestReport:
    """What a reader found in one file."""

    path: Path
    present: bool
    validation_state: str | None = None
    signer_trusted: bool | None = None
    assertions: dict | None = None
    error: str | None = None

    @property
    def compliance(self) -> dict | None:
        return (self.assertions or {}).get(ASSERTION_LABEL)


def _assertions_by_label(active: dict) -> dict:
    """Labels map to data, with versions folded in.

    A reader hands back `c2pa.actions.v2` for an assertion written as
    `c2pa.actions`, so an exact-match lookup would quietly find nothing.
    """
    out = {}
    for assertion in active.get("assertions") or []:
        label = assertion.get("label", "")
        out[label] = assertion.get("data")
        base = label.rsplit(".v", 1)[0]
        out.setdefault(base, assertion.get("data"))
    return out


def read_manifest(path: Path) -> ManifestReport:
    """Read a file's active manifest back, without asserting anything about it."""
    import c2pa

    path = Path(path)
    try:
        with c2pa.Reader(str(path)) as reader:
            report = json.loads(reader.json())
            state = str(reader.get_validation_state())
            results = reader.get_validation_results() or {}
    except Exception as exc:                      # noqa: BLE001 - any reader failure is "no manifest"
        return ManifestReport(path, present=False, error=f"{type(exc).__name__}: {exc}")

    active = (report.get("manifests") or {}).get(report.get("active_manifest"), {})
    failures = (results.get("activeManifest") or {}).get("failure") or []
    return ManifestReport(
        path=path,
        present=True,
        validation_state=state,
        # The overall state can read "Valid" while the credential is untrusted;
        # the trust question lives in the results, so that is where it is read.
        signer_trusted=not any(
            f.get("code", "").startswith("signingCredential.untrusted") for f in failures
        ),
        assertions=_assertions_by_label(active),
    )


# --------------------------------------------------------------------------- #
# verification against the loop's own log


def actions_ok(report: ManifestReport) -> bool:
    actions = (report.assertions or {}).get(ACTIONS_LABEL) or {}
    return any(
        a.get("action") == "c2pa.created"
        and a.get("digitalSourceType") == TRAINED_ALGORITHMIC_MEDIA
        for a in actions.get("actions") or []
    )


def verify_against_log(report: ManifestReport, expected: dict) -> list[str]:
    """Differences between what the file says and what the loop logged.

    This is the check the project actually makes. Not "a trusted authority
    vouches for this image" -- the development certificates make that
    impossible -- but "the credential is intact and says exactly what our own
    record of the run says".
    """
    if not report.present:
        return [f"no manifest: {report.error}"]

    problems = []
    if report.validation_state and report.validation_state.lower() != "valid":
        problems.append(f"validation state {report.validation_state}")
    if not actions_ok(report):
        problems.append("no c2pa.created action with the trainedAlgorithmicMedia source type")

    found = report.compliance
    if found is None:
        problems.append(f"no {ASSERTION_LABEL} assertion")
        return problems

    for key, want in expected.items():
        got = found.get(key)
        if isinstance(want, dict):
            problems += [
                f"{key}.{inner}: manifest {got.get(inner) if got else None!r}, log {value!r}"
                for inner, value in want.items()
                if not _same(got.get(inner) if isinstance(got, dict) else None, value)
            ]
        elif not _same(got, want):
            problems.append(f"{key}: manifest {got!r}, log {want!r}")
    return problems


def _same(got, want) -> bool:
    if isinstance(want, float) or isinstance(got, float):
        try:
            return abs(float(got) - float(want)) < 1e-6
        except (TypeError, ValueError):
            return False
    return got == want


def tamper_detected(signed: Path, scratch: Path) -> bool:
    """Flip bytes in a copy and check the reader notices.

    The one claim C2PA genuinely supports is that the manifest is bound to
    these pixels. Asserting it on a throwaway copy is cheap, and it is the
    answer to "what does this actually prove?".
    """
    data = bytearray(Path(signed).read_bytes())
    middle = len(data) // 2
    for index in range(middle, min(middle + 512, len(data))):
        data[index] ^= 0xFF
    scratch = Path(scratch)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    scratch.write_bytes(bytes(data))
    report = read_manifest(scratch)
    scratch.unlink(missing_ok=True)
    return (not report.present) or (report.validation_state or "").lower() != "valid"


# --------------------------------------------------------------------------- #
# the run


@dataclass(frozen=True)
class SignedImage:
    prompt_id: str
    brand: str
    source: Path
    signed: Path
    expected: dict


def accepted_records(brand: str, loop_dir: Path = LOOP_DIR) -> dict[str, AttemptRecord]:
    """The attempt the loop accepted for each delivered request."""
    log_path = Path(loop_dir) / f"test_{brand}" / ATTEMPTS_LOG
    log = read_log(log_path)
    if not log:
        raise ValueError(f"no attempt log at {log_path}. Run `make loop` first (T09).")
    return {r.prompt_id: r for r in log if r.passed}


def sign_brand(
    brand: str,
    *,
    certs_pem: str,
    sign_callback: Callable[[bytes], bytes],
    loop_dir: Path = LOOP_DIR,
    out_dir: Path = SIGNED_DIR,
    lora_dir: Path = LORA_DIR,
    config: dict | None = None,
    threshold: float | None = None,
    tsa_url: str | None = None,
    overwrite: bool = False,
) -> list[SignedImage]:
    """Sign every image the loop delivered for one brand."""
    config = config or {}
    base_model = ((config.get("models") or {}).get("sdxl"))
    lora_hash = lora_sha256(brand, lora_dir)
    accepted_dir = Path(loop_dir) / f"test_{brand}" / ACCEPTED_DIR
    target = Path(out_dir) / f"test_{brand}"

    signed = []
    for prompt_id, record in sorted(accepted_records(brand, loop_dir).items()):
        source = accepted_dir / f"{prompt_id}.png"
        if not source.exists():
            raise ValueError(
                f"{source} is missing although the log says {prompt_id} was accepted; "
                "re-run `make loop` so the accepted directory matches its log"
            )
        assertion = compliance_assertion(
            record, base_model=base_model, lora_hash=lora_hash, threshold=threshold
        )
        destination = target / f"{prompt_id}.jpg"
        if overwrite or not destination.exists():
            jpeg = to_jpeg(source, target / f"{prompt_id}.unsigned.jpg")
            sign_file(
                build_manifest(f"{prompt_id}.jpg", assertion),
                jpeg, destination, certs_pem, sign_callback, tsa_url=tsa_url,
            )
            jpeg.unlink(missing_ok=True)
        signed.append(SignedImage(prompt_id, brand, source, destination, assertion))
    return signed


def verify(signed: Sequence[SignedImage], *, scratch_dir: Path | None = None) -> dict:
    """Read every signed file back and compare it with the loop's log."""
    if not signed:
        raise ValueError("nothing was signed; run `make loop` first and then `make sign`")

    failures, states, trusted = [], {}, []
    for item in signed:
        report = read_manifest(item.signed)
        state = report.validation_state or "unreadable"
        states[state] = states.get(state, 0) + 1
        if report.signer_trusted is not None:
            trusted.append(report.signer_trusted)
        problems = verify_against_log(report, item.expected)
        if problems:
            failures.append({"prompt_id": item.prompt_id, "brand": item.brand,
                             "problems": problems})

    verified = len(signed) - len(failures)
    scratch = Path(scratch_dir or signed[0].signed.parent) / ".tamper_probe.jpg"
    return {
        "n_delivered": len(signed),
        "n_signed": len(signed),
        "n_verified": verified,
        "coverage": float(verified / len(signed)),
        "coverage_ci": wilson_ci(verified, len(signed)),
        "failures": failures,
        "validation_states": dict(sorted(states.items())),
        # False with the development certificates, and that is the honest
        # answer: the chain is self-made. Recorded so no reader of this file
        # can mistake a "Valid" state for a trusted signer.
        "signer_trusted": bool(trusted) and all(trusted),
        "tamper_detected": tamper_detected(signed[0].signed, scratch),
        "assertion_label": ASSERTION_LABEL,
        "digital_source_type": TRAINED_ALGORITHMIC_MEDIA,
        "jpeg_quality": JPEG_QUALITY,
    }


# --------------------------------------------------------------------------- #
# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C2PA-sign delivered images and verify (T12).")
    parser.add_argument("--all", action="store_true", help="every configured brand")
    parser.add_argument("--brand")
    parser.add_argument("--make-test-cert", action="store_true",
                        help="generate development signing credentials and exit")
    parser.add_argument("--certs", type=Path, default=CERT_PATH)
    parser.add_argument("--key", type=Path, default=KEY_PATH)
    parser.add_argument("--loop-dir", type=Path, default=LOOP_DIR)
    parser.add_argument("--out", type=Path, default=SIGNED_DIR)
    parser.add_argument("--lora-dir", type=Path, default=LORA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--tsa-url", help="timestamp authority; needs the network")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.make_test_cert:
            cert, key = make_test_certificate(args.certs.parent,
                                              cert_name=args.certs.name, key_name=args.key.name)
            print(f"wrote {cert} and {key}")
            print("These are DEVELOPMENT credentials with a self-made root. Every reader will "
                  "report the signer as untrusted, which is correct. Never use them for anything real.")
            return 0

        config = load_config(args.config)
        brands = list(config.get("brands") or []) if args.all else [args.brand]
        if not brands or brands == [None]:
            parser.error("pass --brand <id>, --all, or --make-test-cert")

        threshold = None
        params_path = Path(
            (config.get("evaluator") or {}).get("params_file", "results/evaluator_params.json")
        )
        if params_path.exists():
            threshold = float(json.loads(params_path.read_text())["threshold"])

        certs_pem, sign_callback = load_credentials(args.certs, args.key)
        signed: list[SignedImage] = []
        for brand in brands:
            items = sign_brand(
                brand, certs_pem=certs_pem, sign_callback=sign_callback,
                loop_dir=args.loop_dir, out_dir=args.out, lora_dir=args.lora_dir,
                config=config, threshold=threshold, tsa_url=args.tsa_url,
                overwrite=args.overwrite,
            )
            print(f"brand {brand}: signed {len(items)} delivered images")
            signed += items

        metrics = verify(signed)
        path = write_result("c2pa", metrics, config, args.results_dir)
        print(f"wrote {path}")
        print(
            f"  coverage {metrics['coverage']:.1%} "
            f"({metrics['n_verified']}/{metrics['n_delivered']}), "
            f"tamper detected: {metrics['tamper_detected']}, "
            f"signer trusted: {metrics['signer_trusted']}"
        )
        for failure in metrics["failures"][:5]:
            print(f"  FAIL {failure['prompt_id']}: {failure['problems'][0]}")
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
