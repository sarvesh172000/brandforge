"""T02: seeded prompt-set generation.

The checks that matter most are the ones protecting hard rules 4 and 5: val and
test must be disjoint, neither may overlap a training caption, and the seeds a
prompt carries must be stable so base/LoRA/LCM runs are genuinely matched.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from brandforge.data.kit import load_kit
from brandforge.data.prompts import (
    HEADROOM_FACTOR,
    SLOT_ORDER,
    Prompt,
    _tokens,
    build,
    check_headroom,
    generate_for_brand,
    load_slots,
    load_training_captions,
    main,
    overlaps_training,
    prompt_for_mode,
    read_jsonl,
    slot_space,
)
from tests.fixtures.synthetic_kit import build_kit, build_prompt_project, slot_vocabularies


def make_sets(tmp_path, **kwargs):
    """Generate both splits for one synthetic brand."""
    captions = kwargs.pop("captions", None)
    slot_size = kwargs.pop("slot_size", 12)
    # side=128: these tests never open the images, and 1024px costs real time.
    build_kit(tmp_path, "a", n_images=2, slot_size=slot_size, captions=captions, side=128)
    kit = load_kit("a", tmp_path / "brands")
    slots = load_slots("a", tmp_path / "brands")
    caption_list = load_training_captions("a", tmp_path / "brands")
    params = {"n_val": 4, "n_test": 10, "seeds_per_prompt": 3, "seed": 0}
    params.update(kwargs)
    return kit, slots, generate_for_brand(kit, slots, caption_list, **params)


# --------------------------------------------------------------------------- #
# splits are sacred (hard rule 4)
# --------------------------------------------------------------------------- #
def test_val_and_test_are_disjoint(tmp_path):
    _, _, sets = make_sets(tmp_path)
    val = {r.prompt for r in sets["val"]}
    test = {r.prompt for r in sets["test"]}
    assert len(val) == 4 and len(test) == 10
    assert val.isdisjoint(test)


def test_every_prompt_within_a_split_is_unique(tmp_path):
    _, _, sets = make_sets(tmp_path, n_val=10, n_test=40)
    for records in sets.values():
        prompts = [r.prompt for r in records]
        assert len(prompts) == len(set(prompts))
        ids = [r.id for r in records]
        assert len(ids) == len(set(ids))


def test_prompts_do_not_overlap_training_captions(tmp_path):
    """Bar subject 03 from every setting, so it cannot appear at all.

    A single banned (subject, setting) pair is ~0.7% of a 12^4 space, so a test
    that bans one pair passes whether or not rejection runs. Banning all twelve
    of subject 03's settings makes the assertion bite: without rejection, subject
    03 would appear in 80 draws with probability 1 - (11/12)^80, about 99.9%.
    """
    captions = [f"syn style, subject 03, setting {i:02d}, composition 00, lighting 00" for i in range(12)]
    _, _, sets = make_sets(tmp_path, captions=captions, n_val=20, n_test=60)
    everything = sets["val"] + sets["test"]
    assert len(everything) == 80
    assert not any(r.subject == "subject 03" for r in everything)
    # The control: with no captions the same draw does surface subject 03.
    _, _, unfiltered = make_sets(tmp_path, captions=None, n_val=20, n_test=60)
    assert any(r.subject == "subject 03" for r in unfiltered["val"] + unfiltered["test"])


def test_overlap_rejects_only_the_pair_not_either_slot_alone(tmp_path):
    """subject 03 stays usable in the one setting no caption pairs it with.

    Asserted deterministically rather than by drawing and hoping: the surviving
    pair is 1/144 of the space, so an integration test that waits for it to turn
    up in 80 draws succeeds about 43% of the time.
    """
    captions = [f"syn style, subject 03, setting {i:02d}, composition 00, lighting 00" for i in range(11)]
    caption_tokens = [_tokens(c) for c in captions]
    assert overlaps_training("subject 03", "setting 05", caption_tokens)
    assert not overlaps_training("subject 03", "setting 11", caption_tokens)
    assert not overlaps_training("subject 07", "setting 05", caption_tokens)

    _, _, sets = make_sets(tmp_path, captions=captions, n_val=20, n_test=60)
    using_03 = [r for r in sets["val"] + sets["test"] if r.subject == "subject 03"]
    assert all(r.setting == "setting 11" for r in using_03)


def test_overlaps_training_matches_whole_tokens_only():
    captions = [["syn", "style", "a", "shoebox", "on", "a", "bench"]]
    # "shoe" appears inside "shoebox" but is not the same token.
    assert not overlaps_training("shoe", "bench", captions)
    assert overlaps_training("shoebox", "bench", captions)


def test_overlaps_training_needs_both_in_the_same_caption():
    captions = [["syn", "style", "a", "red", "shoe"], ["syn", "style", "wet", "asphalt"]]
    assert not overlaps_training("red shoe", "wet asphalt", captions)
    captions.append(["syn", "style", "a", "red", "shoe", "on", "wet", "asphalt"])
    assert overlaps_training("red shoe", "wet asphalt", captions)


# --------------------------------------------------------------------------- #
# determinism and matched seeds (hard rule 5)
# --------------------------------------------------------------------------- #
def test_generation_is_deterministic(tmp_path):
    _, _, first = make_sets(tmp_path)
    _, _, second = make_sets(tmp_path)
    for split in ("val", "test"):
        assert [r.prompt for r in first[split]] == [r.prompt for r in second[split]]
        assert [r.seeds for r in first[split]] == [r.seeds for r in second[split]]


def test_each_prompt_carries_the_configured_number_of_seeds(tmp_path):
    _, _, sets = make_sets(tmp_path, seeds_per_prompt=3)
    for records in sets.values():
        for r in records:
            assert len(r.seeds) == 3
            assert all(isinstance(s, int) and 0 <= s < 2**31 for s in r.seeds)


def test_seeds_depend_on_position_not_draw_order(tmp_path):
    """Widening the test split must not reseed the val prompts."""
    _, _, narrow = make_sets(tmp_path, n_val=4, n_test=10)
    _, _, wide = make_sets(tmp_path, n_val=4, n_test=60)
    assert [r.seeds for r in narrow["val"]] == [r.seeds for r in wide["val"]]


def test_different_brands_get_different_prompts(tmp_path):
    build_kit(tmp_path, "a", n_images=2, slot_size=12, trigger="syna style")
    build_kit(tmp_path, "b", n_images=2, slot_size=12, trigger="synb style", seed_offset=500)
    out = {}
    for brand_id in ("a", "b"):
        kit = load_kit(brand_id, tmp_path / "brands")
        slots = load_slots(brand_id, tmp_path / "brands")
        out[brand_id] = generate_for_brand(
            kit, slots, [], n_val=4, n_test=10, seeds_per_prompt=3, seed=0
        )
    a_ids = [r.prompt for r in out["a"]["test"]]
    b_ids = [r.prompt for r in out["b"]["test"]]
    assert a_ids != b_ids


# --------------------------------------------------------------------------- #
# the trigger lives outside the prompt text
# --------------------------------------------------------------------------- #
def test_prompt_text_excludes_the_trigger(tmp_path):
    kit, _, sets = make_sets(tmp_path)
    for r in sets["test"]:
        assert kit.trigger not in r.prompt
        assert r.trigger == kit.trigger


def test_prompt_for_mode(tmp_path):
    kit, _, sets = make_sets(tmp_path)
    record = sets["val"][0]
    assert prompt_for_mode(record, "base") == record.prompt
    assert prompt_for_mode(record, "lora") == f"{kit.trigger}, {record.prompt}"
    assert prompt_for_mode(record, "lora_lcm") == f"{kit.trigger}, {record.prompt}"
    with pytest.raises(ValueError, match="unknown mode"):
        prompt_for_mode(record, "nonsense")


def test_prompt_for_mode_accepts_a_plain_dict(tmp_path):
    _, _, sets = make_sets(tmp_path)
    as_dict = json.loads(sets["val"][0].to_json())
    assert prompt_for_mode(as_dict, "lora").startswith(as_dict["trigger"])


def test_prompt_follows_the_slot_grammar(tmp_path):
    _, _, sets = make_sets(tmp_path)
    for r in sets["test"]:
        assert r.prompt == f"{r.subject}, {r.setting}, {r.composition}, {r.lighting}"


# --------------------------------------------------------------------------- #
# the headroom rule
# --------------------------------------------------------------------------- #
def test_headroom_rule_rejects_narrow_vocabularies():
    slots = slot_vocabularies(3)  # 81 combinations
    assert slot_space(slots) == 81
    with pytest.raises(ValueError, match="slot space"):
        check_headroom(slots, 240)


def test_headroom_rule_accepts_the_committed_vocabularies():
    """The real brand kits must satisfy the rule at the configured sizes."""
    config = yaml.safe_load(Path("configs/default.yaml").read_text())
    n_total = config["prompts"]["n_val"] + config["prompts"]["n_test"]
    for brand_id in config["brands"]:
        slots = load_slots(brand_id)
        check_headroom(slots, n_total)
        assert slot_space(slots) >= HEADROOM_FACTOR * n_total


def test_generation_enforces_headroom(tmp_path):
    with pytest.raises(ValueError, match="slot space"):
        make_sets(tmp_path, slot_size=3, n_val=4, n_test=10)


def test_slot_space_is_the_product(tmp_path):
    build_kit(tmp_path, "a", n_images=1, slot_size=5)
    slots = load_slots("a", tmp_path / "brands")
    assert slot_space(slots) == 5 ** len(SLOT_ORDER)


# --------------------------------------------------------------------------- #
# slot file validation
# --------------------------------------------------------------------------- #
def test_missing_slot_key_is_rejected(tmp_path):
    build_kit(tmp_path, "a", n_images=1, slot_size=12)
    path = tmp_path / "brands" / "a" / "prompt_slots.yaml"
    data = yaml.safe_load(path.read_text())
    del data["lighting"]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="lighting"):
        load_slots("a", tmp_path / "brands")


def test_repeated_slot_value_is_rejected(tmp_path):
    build_kit(tmp_path, "a", n_images=1, slot_size=12)
    path = tmp_path / "brands" / "a" / "prompt_slots.yaml"
    data = yaml.safe_load(path.read_text())
    data["subject"][1] = data["subject"][0]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="repeats"):
        load_slots("a", tmp_path / "brands")


# --------------------------------------------------------------------------- #
# the CLI
# --------------------------------------------------------------------------- #
def test_build_writes_one_file_per_split_and_brand(tmp_path, monkeypatch):
    captions = ["syn style, a thing, a place, composition 00, lighting 00"] * 2
    build_prompt_project(tmp_path, brands=("a", "b"), captions=captions)
    monkeypatch.chdir(tmp_path)
    written = build()
    assert set(written) == {"val_a", "test_a", "val_b", "test_b"}
    for key, path in written.items():
        rows = read_jsonl(path)
        assert rows and all(r["overlap_checked"] for r in rows)
        assert all(r["split"] in key for r in rows)


def test_cli_refuses_when_captions_are_missing(tmp_path, monkeypatch, capsys):
    build_prompt_project(tmp_path)
    for child in (tmp_path / "brands" / "a" / "train").iterdir():
        child.unlink()
    monkeypatch.chdir(tmp_path)
    assert main([]) == 1
    assert "overlap check cannot run" in capsys.readouterr().err


def test_allow_missing_captions_marks_the_set_unverified(tmp_path, monkeypatch):
    build_prompt_project(tmp_path)
    (tmp_path / "brands" / "a" / "train" / "metadata.jsonl").unlink()
    monkeypatch.chdir(tmp_path)
    assert main(["--allow-missing-captions"]) == 0
    rows = read_jsonl(tmp_path / "prompts" / "test_a.jsonl")
    assert rows and not any(r["overlap_checked"] for r in rows)


def test_written_records_round_trip(tmp_path, monkeypatch):
    build_prompt_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    build()
    rows = read_jsonl(tmp_path / "prompts" / "val_a.jsonl")
    restored = [Prompt(**row) for row in rows]
    assert [r.id for r in restored] == [f"val_a_{i:04d}" for i in range(len(restored))]


def test_prompt_extra_is_appended_to_what_is_sent_not_to_the_request():
    """The regenerate loop's palette fix rides here (docs/02 §3.7). `prompt`
    must stay the original request, because that is the text CLIPScore is
    measured against -- fold the fix in and the evaluator grades the image
    against our own patch, and alignment drifts up with every retry.
    """
    record = {
        "prompt": "a shoe on a rock, wide shot, hard light",
        "trigger": "syn style",
        "prompt_extra": "slate blue, bone",
    }

    assert prompt_for_mode(record, "base") == (
        "a shoe on a rock, wide shot, hard light, slate blue, bone"
    )
    assert prompt_for_mode(record, "lora") == (
        "syn style, a shoe on a rock, wide shot, hard light, slate blue, bone"
    )
    assert record["prompt"] == "a shoe on a rock, wide shot, hard light"


def test_a_record_without_prompt_extra_is_unchanged():
    """Every prompt in prompts/*.jsonl is one of these; the field is set at
    request time and never written to the committed sets."""
    record = {"prompt": "a shoe", "trigger": "syn style"}

    assert prompt_for_mode(record, "lora") == "syn style, a shoe"
    assert prompt_for_mode({**record, "prompt_extra": ""}, "lora") == "syn style, a shoe"
