"""T07: the rating session underneath the Gradio app (docs/02 §3.6).

Three properties carry the human numbers, and all three are testable without a
browser: the rater sees nothing that reveals the source, each rater's order is
their own but reproducible, and every submit lands on disk immediately.

The Gradio layer itself is a thin wrapper over `RatingSession`; the test that
builds it is skipped where gradio is not installed.
"""
from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brandforge.human.rating_app import (
    RATING_COLUMNS,
    TASKS,
    RatingSession,
    append_rating,
    blind_name,
    load_session_items,
    main,
    normalize_publishable,
    normalize_score,
    rated_by,
    rater_order,
    rater_view,
)
from brandforge.human.rating_set import HIDDEN_COLUMNS, RatingItem, write_set
from tests.fixtures.synthetic_kit import photo_like

FIXED_NOW = datetime(2026, 11, 20, 9, 30, tzinfo=UTC)


def _items(tmp_path: Path, n: int = 8) -> list[RatingItem]:
    """n items alternating brand and source, each backed by a real PNG."""
    items = []
    for i in range(n):
        brand = "ab"[i % 2]
        source = ("base", "lora", "cross")[i % 3]
        adapter = {"base": "", "lora": brand, "cross": "ba"[i % 2]}[source]
        path = tmp_path / "gen" / f"val_{brand}_{source}" / f"val_{brand}_{i:04d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        photo_like(i, 32).save(path)
        items.append(
            RatingItem(
                item_id=f"{brand}_{source}_val_{brand}_{i:04d}",
                board_brand=brand,
                source=source,
                adapter_brand=adapter,
                mode="base" if source == "base" else "lora",
                prompt_id=f"val_{brand}_{i:04d}",
                seed=1000 + i,
                image_path=str(path),
                split=("calib", "heldout")[i % 2],
            )
        )
    return items


def _boards(tmp_path: Path) -> dict[str, Path]:
    boards = {}
    for brand in ("a", "b"):
        path = tmp_path / "human" / f"brand_board_{brand}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        photo_like(99, 32).save(path)
        boards[brand] = path
    return boards


def _task(tmp_path: Path, mode: str = "rating"):
    from dataclasses import replace

    return replace(
        TASKS[mode],
        set_path=tmp_path / "set.csv",
        ratings_path=tmp_path / f"{mode}_ratings.csv",
    )


def _session(tmp_path: Path, rater: str = "r1", mode: str = "rating", n: int = 8, clock=None):
    items = _items(tmp_path, n)
    return RatingSession(
        items, rater, _task(tmp_path, mode), _boards(tmp_path),
        stage_dir=tmp_path / "stage",
        clock=clock or (lambda: 0.0), now=lambda: FIXED_NOW,
    )


# --------------------------------------------------------------------------- #
# order


def test_a_raters_order_is_the_same_every_time_they_return(tmp_path: Path) -> None:
    """Keyed on the rater id, not a fresh draw: a rater who closes the tab must
    resume their own order instead of starting a new one and re-rating items."""
    items = _items(tmp_path)

    assert [i.item_id for i in rater_order(items, "r1")] == [i.item_id for i in rater_order(items, "r1")]


def test_two_raters_see_different_orders(tmp_path: Path) -> None:
    """Order effects must not line up across raters, or they inflate alpha."""
    items = _items(tmp_path, 20)
    orders = {r: [i.item_id for i in rater_order(items, r)] for r in ("r1", "r2", "r3")}

    assert len({tuple(o) for o in orders.values()}) == 3
    assert all(sorted(o) == sorted(orders["r1"]) for o in orders.values())


def test_a_session_needs_a_rater_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\?rater="):
        rater_order(_items(tmp_path), "")


# --------------------------------------------------------------------------- #
# blindness


def test_the_rater_view_reveals_nothing_about_the_source(tmp_path: Path) -> None:
    """The one property that makes "publishable" a judgement about the picture."""
    session = _session(tmp_path)
    assert set(HIDDEN_COLUMNS) == {"source", "adapter_brand", "mode", "split"}

    seen_sources = set()
    while not session.finished:
        item, view = session.current, rater_view(session)
        # The image is served from a blinded link, not from runs/gen/val_a_cross_b/.
        assert Path(view.image_path).name == blind_name(item.item_id)
        assert Path(view.image_path).read_bytes() == Path(item.image_path).read_bytes()

        shown = f"{view.image_path} {view.board_path} {view.brand} {view.progress}"
        # The brand is on the board by design; the rest must be unreachable. Each
        # token below is >1 character, so a hex digest cannot contain one by luck.
        tokens = {
            item.source, item.split, item.mode, item.prompt_id,
            Path(item.image_path).name, Path(item.image_path).parent.name,
        }
        leaked = sorted(tok for tok in tokens if tok and tok in shown)
        assert leaked == [], f"the rater can see {leaked}"

        seen_sources.add(item.source)
        session.submit(3, "no")

    assert seen_sources == {"base", "lora", "cross"}, "the loop must cover every source"


def test_the_view_counts_the_whole_set_not_the_queue(tmp_path: Path) -> None:
    session = _session(tmp_path, n=8)
    assert (rater_view(session).position, rater_view(session).total) == (1, 8)
    session.submit(4, "yes")
    assert rater_view(session).progress == "image 2 of 8"


# --------------------------------------------------------------------------- #
# submit


def test_a_submit_writes_one_full_row(tmp_path: Path) -> None:
    session = _session(tmp_path)
    item = session.current
    row = session.submit(4, "yes", "  nice light\nbut busy  ")

    with Path(session.task.ratings_path).open(newline="") as handle:
        written = list(csv.DictReader(handle))

    assert len(written) == 1
    assert tuple(written[0]) == RATING_COLUMNS
    assert written[0] == {
        "rater_id": "r1", "item_id": item.item_id, "score": "4", "publishable": "1",
        "note": "nice light but busy", "app_mode": "rating", "order_index": "0",
        "seconds": "0.0", "rated_at": FIXED_NOW.isoformat(timespec="seconds"),
    }
    assert row["item_id"] == item.item_id


def test_submitting_advances_and_then_stops(tmp_path: Path) -> None:
    session = _session(tmp_path, n=3)
    for _ in range(3):
        session.submit(3, "no")

    assert session.finished
    assert rater_view(session) is None
    assert "3 of 3 rated" in session.progress()
    with pytest.raises(ValueError, match="rated every image"):
        session.submit(3, "no")


def test_a_restart_resumes_where_the_rater_stopped(tmp_path: Path) -> None:
    first = _session(tmp_path, n=6)
    rated = [first.submit(3, "no")["item_id"] for _ in range(2)]

    resumed = _session(tmp_path, n=6)

    assert resumed.done_before == 2
    assert len(resumed.queue) == 4
    assert all(i.item_id not in rated for i in resumed.queue)
    assert rater_view(resumed).position == 3
    # A second rater starts from the top of their own order.
    assert len(_session(tmp_path, rater="r2", n=6).queue) == 6


def test_the_clock_measures_time_on_the_item(tmp_path: Path) -> None:
    ticks = iter([0.0, 2.5, 2.5, 9.0, 9.0])
    session = _session(tmp_path, n=2, clock=lambda: next(ticks))

    assert session.submit(3, "no")["seconds"] == 2.5
    assert session.submit(3, "no")["seconds"] == 6.5


def test_ratings_from_other_raters_are_not_counted_as_mine(tmp_path: Path) -> None:
    first = _session(tmp_path, n=4)
    first.submit(3, "no")
    other = _session(tmp_path, rater="r2", n=4)
    other.submit(5, "yes")

    path = first.task.ratings_path
    assert len(rated_by(path, "r1")) == len(rated_by(path, "r2")) == 1
    assert rated_by(path, "nobody") == set()
    # r1 resuming skips only r1's own row, even though r2 has written one too.
    assert len(_session(tmp_path, n=4).queue) == 3


# --------------------------------------------------------------------------- #
# validation


@pytest.mark.parametrize("bad", [0, 6, -1, "", "ok", None])
def test_a_score_outside_the_rubric_is_refused(bad) -> None:
    with pytest.raises(ValueError):
        normalize_score(bad, needed=True)


@pytest.mark.parametrize("value,expected", [(1, 1), ("3", 3), (5.0, 5), (4.4, 4)])
def test_scores_in_range_are_accepted(value, expected) -> None:
    assert normalize_score(value, needed=True) == expected


def test_the_spotcheck_asks_publishable_only(tmp_path: Path) -> None:
    """docs/02 §3.6: accepted loop images get a yes/no, not a 1-5."""
    session = _session(tmp_path, mode="spotcheck", n=2)
    row = session.submit(None, "yes", "")

    assert session.task.needs_score is False
    assert row["score"] == ""
    assert row["app_mode"] == "spotcheck"
    assert normalize_score(None, needed=False) == ""


@pytest.mark.parametrize("value,expected", [(True, 1), ("yes", 1), ("Y", 1), (False, 0), ("no", 0), ("0", 0)])
def test_publishable_accepts_the_obvious_spellings(value, expected) -> None:
    assert normalize_publishable(value) == expected


def test_publishable_refuses_anything_else() -> None:
    with pytest.raises(ValueError, match="yes or no"):
        normalize_publishable("maybe")


def test_append_rating_refuses_an_unknown_column(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown rating columns"):
        append_rating(tmp_path / "r.csv", {"rater_id": "r1", "confidence": 2})


def test_append_rating_writes_the_header_once(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    for i in range(3):
        append_rating(path, {"rater_id": "r1", "item_id": f"x{i}", "score": 3})

    lines = path.read_text().splitlines()
    assert lines[0] == ",".join(RATING_COLUMNS)
    assert len(lines) == 4


def test_a_session_will_not_start_without_the_board(tmp_path: Path) -> None:
    boards = _boards(tmp_path)
    del boards["b"]

    with pytest.raises(ValueError, match=r"no brand board for \['b'\]"):
        RatingSession(_items(tmp_path), "r1", _task(tmp_path), boards,
                      stage_dir=tmp_path / "stage")


# --------------------------------------------------------------------------- #
# CLI and set loading


def test_a_set_with_missing_images_is_refused_before_a_rater_sits_down(tmp_path: Path) -> None:
    task = _task(tmp_path)
    items = _items(tmp_path, 4)
    Path(items[2].image_path).unlink()
    write_set(items, task.set_path)

    with pytest.raises(ValueError, match="1 of 4 images"):
        load_session_items(task)


def test_load_session_items_returns_the_whole_set(tmp_path: Path) -> None:
    task = _task(tmp_path)
    write_set(_items(tmp_path, 4), task.set_path)

    assert len(load_session_items(task)) == 4


def test_main_reports_a_missing_set_instead_of_launching(tmp_path: Path, capsys) -> None:
    assert main(["--mode", "rating", "--set", str(tmp_path / "nope.csv")]) == 1
    assert "no rating set" in capsys.readouterr().err


def test_main_reports_missing_boards_instead_of_launching(tmp_path: Path, capsys) -> None:
    write_set(_items(tmp_path, 4), tmp_path / "set.csv")

    assert main([
        "--set", str(tmp_path / "set.csv"), "--out", str(tmp_path / "out.csv"),
        "--boards", str(tmp_path / "empty"), "--stage", str(tmp_path / "stage"),
    ]) == 1
    assert "no brand board" in capsys.readouterr().err


def test_the_gradio_app_builds(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    from brandforge.human.rating_app import build_ui

    demo = build_ui(_task(tmp_path), _items(tmp_path, 4), _boards(tmp_path),
                    stage_dir=tmp_path / "stage")
    assert demo is not None
