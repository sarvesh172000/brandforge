"""T09: what the loop changes after a failure, and what it must never change.

The policy is the part of the loop that cannot be debugged from a results file
afterwards -- a wrong fix rule just shows up as a slightly worse acceptance
rate -- so it is tested directly, as pure functions.
"""
from __future__ import annotations

import pytest

from brandforge.data.kit import load_kit
from brandforge.data.prompts import prompt_for_mode
from brandforge.loop.policy import (
    DEFAULT_STYLE_MAX,
    TEXT_NEGATIVES,
    RequestState,
    apply_fixes,
    fail_reasons,
)
from tests.fixtures.loop_world import TEST_PARAMS, signal_row
from tests.fixtures.synthetic_kit import PALETTE_WORDS, build_kit


@pytest.fixture
def kit(tmp_path):
    build_kit(tmp_path, "a", n_images=2, side=128)
    return load_kit("a", tmp_path / "brands")


def _state(**kw) -> RequestState:
    return RequestState(
        prompt_id="test_a_0000",
        brand="a",
        prompt="a shoe on a rock, wide shot, hard light",
        trigger="syn style",
        negative_prompt="text, watermark",
        seeds=(11, 22, 33),
        **kw,
    )


# --------------------------------------------------------------------------- #
# reading the failure


def test_a_passing_attempt_has_no_reasons() -> None:
    assert fail_reasons(signal_row("pass"), TEST_PARAMS) == []


@pytest.mark.parametrize("verdict", ["text", "safety"])
def test_a_gate_failure_is_named_as_itself(verdict) -> None:
    """Gates are reported even when the score is fine, because they are the
    reason the image is rejected regardless of what the score says."""
    assert fail_reasons(signal_row(verdict), TEST_PARAMS) == [verdict]


@pytest.mark.parametrize("verdict", ["palette", "style", "clipscore"])
def test_a_score_failure_names_the_weak_signal(verdict) -> None:
    """`decide()` would say "score", which no fix rule can act on."""
    assert fail_reasons(signal_row(verdict), TEST_PARAMS) == [verdict]


def test_two_weak_signals_are_both_named() -> None:
    row = signal_row("palette", style=0.2)
    assert fail_reasons(row, TEST_PARAMS) == ["palette", "style"]


def test_a_failure_with_nothing_below_the_mean_still_names_something() -> None:
    """When the fitted threshold sits above the calibration mean, an image can
    fail with every signal at or above that mean. Without a fallback the loop
    would have no fix to apply and would retry identical inputs."""
    reasons = fail_reasons(signal_row("flat", above_threshold=False), TEST_PARAMS)

    assert len(reasons) == 1
    assert reasons[0] in ("palette", "style", "clipscore")


def test_a_gate_failure_reports_the_score_too_when_the_score_also_failed() -> None:
    row = signal_row("text", palette=0.2)
    assert fail_reasons(row, TEST_PARAMS) == ["text", "palette"]


# --------------------------------------------------------------------------- #
# the fixes


def test_the_palette_fix_appends_the_brand_words_without_touching_the_request(kit) -> None:
    """CLIPScore is measured against `prompt`; folding the fix into it would
    grade the image against our own patch."""
    before = _state()
    after = apply_fixes(before, ["palette"], kit)

    assert after.prompt == before.prompt
    assert after.prompt_extra == ", ".join(PALETTE_WORDS)
    assert prompt_for_mode(after.as_record(), "lora") == (
        f"syn style, {before.prompt}, {', '.join(PALETTE_WORDS)}"
    )


def test_the_palette_fix_does_not_pile_up_across_attempts(kit) -> None:
    once = apply_fixes(_state(), ["palette"], kit)
    twice = apply_fixes(once, ["palette"], kit)

    assert twice.prompt_extra == once.prompt_extra


def test_the_text_fix_strengthens_the_negative_prompt(kit) -> None:
    after = apply_fixes(_state(), ["text"], kit)

    assert after.negative_prompt.startswith("text, watermark")
    for phrase in TEXT_NEGATIVES.split(", "):
        assert phrase in after.negative_prompt
    # "text" and "watermark" were already there; they are not duplicated.
    assert after.negative_prompt.count("watermark") == 1


def test_the_style_fix_raises_the_weight_and_stops_at_the_cap(kit) -> None:
    state = _state(adapter_weight=1.0)
    for expected in (1.1, 1.2, 1.2):
        state = apply_fixes(state, ["style"], kit, style_step=0.1, style_max=DEFAULT_STYLE_MAX)
        assert state.adapter_weight == expected


def test_a_safety_failure_changes_nothing_but_the_seed(kit) -> None:
    """docs/02 §4: safety is a hard gate precisely so it cannot be traded away.
    A retry policy that relaxed anything here would re-introduce that trade."""
    before = _state()
    after = apply_fixes(before, ["safety"], kit)

    assert after.prompt == before.prompt
    assert after.prompt_extra == before.prompt_extra
    assert after.negative_prompt == before.negative_prompt
    assert after.adapter_weight == before.adapter_weight
    assert after.seed != before.seed
    assert after.differs_from(before)


def test_a_clipscore_failure_changes_nothing_but_the_seed(kit) -> None:
    """Editing the request to chase alignment would answer a different question."""
    before = _state()
    after = apply_fixes(before, ["clipscore"], kit)

    assert (after.prompt, after.prompt_extra, after.negative_prompt) == (
        before.prompt, before.prompt_extra, before.negative_prompt
    )
    assert after.seed != before.seed


def test_several_reasons_are_all_fixed_at_once(kit) -> None:
    after = apply_fixes(_state(), ["text", "palette", "style"], kit)

    assert after.prompt_extra
    assert "typography" in after.negative_prompt
    assert after.adapter_weight == 1.1
    assert after.attempt == 2


def test_every_fix_leaves_the_next_attempt_different(kit) -> None:
    before = _state()
    for reason in ("palette", "style", "text", "safety", "clipscore"):
        assert apply_fixes(before, [reason], kit).differs_from(before), reason


# --------------------------------------------------------------------------- #
# seeds


def test_each_attempt_takes_its_own_seed() -> None:
    state = _state()
    assert [state.seed, _state(attempt=2).seed, _state(attempt=3).seed] == [11, 22, 33]


def test_running_out_of_seeds_points_at_the_config() -> None:
    with pytest.raises(ValueError, match="seeds_per_prompt"):
        _ = RequestState(
            prompt_id="test_a_0000", brand="a", prompt="x", trigger="t",
            negative_prompt="n", seeds=(1, 2), attempt=3,
        ).seed
