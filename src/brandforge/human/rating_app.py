"""The Gradio rating app, and the session logic underneath it (docs/02 §3.6).

Two modes over one app, as the Makefile calls it:

* `--mode rating`    120 images, brand board beside each, score 1-5 +
                     publishable yes/no + note  -> `human/ratings.csv`
* `--mode spotcheck` 50 loop-accepted images, publishable yes/no + note only
                     -> `human/spotcheck_ratings.csv`

Three properties the measurement depends on, all in `RatingSession` rather than
in the UI, so they are testable without a browser or a GPU:

1. **Blind to source.** `rater_view()` returns the image and the board and
   nothing else -- and the image is served from a staging link whose name is a
   digest, because the real path is `runs/gen/val_a_cross_b/val_a_0007.png` and
   a browser puts that in the DOM. Nothing a rater can see says base, LoRA,
   cross brand, calib or heldout. If a rater could tell which images came from
   the LoRA, "publishable" would stop being a judgement about the picture.
   (The digest is obfuscation, not secrecy: it stops a curious rater reading
   the answer off a URL, which is the only threat here.)
2. **Shuffled per rater, stably.** The order is a hash of the rater id, not a
   fresh random draw, so order effects do not line up across raters *and* a
   rater who closes the tab resumes where they stopped rather than starting a
   new order and re-rating items.
3. **Append-only, resumable.** Every submit appends one row immediately. A
   crash costs the item in hand, never the session; a restart skips what this
   rater already rated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brandforge.data.kit import load_config
from brandforge.human.board import HUMAN_DIR, load_boards
from brandforge.human.rating_set import (
    RATING_SET_PATH,
    SPOTCHECK_SET_PATH,
    RatingItem,
    read_set,
)

RATINGS_PATH = HUMAN_DIR / "ratings.csv"
SPOTCHECK_RATINGS_PATH = HUMAN_DIR / "spotcheck_ratings.csv"
#: Blinded links the app serves images from (gitignored, rebuilt per session).
STAGE_DIR = HUMAN_DIR / ".stage"

RATING_COLUMNS = (
    "rater_id", "item_id", "score", "publishable", "note",
    "app_mode", "order_index", "seconds", "rated_at",
)
SCORE_RANGE = (1, 5)
#: Below this, a rating is almost certainly a mis-click rather than a judgement.
#: Recorded, never dropped here -- T08 decides what to do with it.
FAST_RATING_SECONDS = 1.5

RUBRIC = (
    "**5** - could run in this brand's campaign as is  \n"
    "**3** - right feel, but off-palette or the wrong treatment  \n"
    "**1** - clearly not this brand, or unusable"
)


@dataclass(frozen=True)
class RatingTask:
    """What one `--mode` is: which set to read, where to append, what to ask."""

    name: str
    set_path: Path
    ratings_path: Path
    needs_score: bool
    title: str


TASKS = {
    "rating": RatingTask(
        name="rating",
        set_path=RATING_SET_PATH,
        ratings_path=RATINGS_PATH,
        needs_score=True,
        title="Brand rating",
    ),
    "spotcheck": RatingTask(
        name="spotcheck",
        set_path=SPOTCHECK_SET_PATH,
        ratings_path=SPOTCHECK_RATINGS_PATH,
        needs_score=False,
        title="Publishable spot-check",
    ),
}


# --------------------------------------------------------------------------- #
# ratings CSV


def append_rating(path: Path, row: dict[str, Any]) -> Path:
    """Append one rating, writing the header if the file is new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unknown = sorted(set(row) - set(RATING_COLUMNS))
    if unknown:
        raise ValueError(f"unknown rating columns {unknown}; expected {list(RATING_COLUMNS)}")
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RATING_COLUMNS))
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RATING_COLUMNS})
    return path


def read_ratings(path: Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rated_by(path: Path, rater_id: str) -> set[str]:
    """Item ids this rater has already submitted, so a restart resumes."""
    return {r["item_id"] for r in read_ratings(path) if r.get("rater_id") == rater_id}


# --------------------------------------------------------------------------- #
# blinded staging


def blind_name(item_id: str) -> str:
    """An opaque, stable file name for one item, carrying no source in it."""
    return hashlib.blake2b(item_id.encode(), digest_size=10).hexdigest() + ".png"


def stage_images(items: list[RatingItem], stage_dir: Path = STAGE_DIR) -> dict[str, Path]:
    """Link each image under a blinded name. Returns {item_id: staged path}.

    A symlink costs nothing and keeps `runs/` the single copy of the pixels; a
    file system that refuses links falls back to a copy.
    """
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    for item in items:
        source = Path(item.image_path).resolve()
        target = stage_dir / blind_name(item.item_id)
        if not target.exists():
            try:
                target.symlink_to(source)
            except OSError:  # pragma: no cover - platform dependent
                target.write_bytes(source.read_bytes())
        staged[item.item_id] = target
    return staged


# --------------------------------------------------------------------------- #
# ordering


def rater_order(items: list[RatingItem], rater_id: str) -> list[RatingItem]:
    """A per-rater shuffle that is the same every time that rater returns.

    Keyed on (rater id, item id) so two raters get unrelated orders while each
    rater's own order is reproducible.
    """
    if not rater_id:
        raise ValueError("a rating session needs a rater id (open the app with ?rater=<id>)")

    def key(item: RatingItem) -> bytes:
        return hashlib.blake2b(f"{rater_id}/{item.item_id}".encode(), digest_size=16).digest()

    return sorted(items, key=key)


# --------------------------------------------------------------------------- #
# session


def normalize_publishable(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in ("yes", "y", "true", "1"):
        return 1
    if text in ("no", "n", "false", "0"):
        return 0
    raise ValueError(f"publishable must be yes or no, got {value!r}")


def normalize_score(value: Any, *, needed: bool) -> int | str:
    if not needed:
        return ""
    try:
        score = round(float(value))
    except (TypeError, ValueError):
        raise ValueError(f"score must be a whole number {SCORE_RANGE[0]}-{SCORE_RANGE[1]}, got {value!r}") from None
    if not SCORE_RANGE[0] <= score <= SCORE_RANGE[1]:
        raise ValueError(f"score {score} is outside {SCORE_RANGE[0]}-{SCORE_RANGE[1]}")
    return score


@dataclass(frozen=True)
class RaterView:
    """Everything the rater is allowed to see about the current item."""

    image_path: str
    board_path: str
    brand: str              # the board's brand, which is on the board anyway
    position: int           # 1-based, within this rater's queue
    total: int

    @property
    def progress(self) -> str:
        return f"image {self.position} of {self.total}"


class RatingSession:
    """One rater's pass over one set: queue, submit, resume."""

    def __init__(
        self,
        items: list[RatingItem],
        rater_id: str,
        task: RatingTask,
        boards: dict[str, Path],
        *,
        stage_dir: Path = STAGE_DIR,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.rater_id = rater_id
        self.task = task
        self.boards = {k: str(v) for k, v in boards.items()}
        self._clock = clock
        self._now = now

        missing_board = sorted({i.board_brand for i in items} - set(self.boards))
        if missing_board:
            raise ValueError(f"no brand board for {missing_board}; run `make boards` first")

        done = rated_by(task.ratings_path, rater_id)
        self.total = len(items)
        self.done_before = len(done)
        self.queue = [i for i in rater_order(items, rater_id) if i.item_id not in done]
        self.staged = stage_images(self.queue, stage_dir)
        self.stage_dir = Path(stage_dir)
        self._index = 0
        self._shown_at = self._clock()

    @property
    def current(self) -> RatingItem | None:
        return self.queue[self._index] if self._index < len(self.queue) else None

    @property
    def finished(self) -> bool:
        return self.current is None

    def view(self) -> RaterView | None:
        """The blind view of the current item, or None when the queue is done."""
        item = self.current
        if item is None:
            return None
        return RaterView(
            image_path=str(self.staged[item.item_id]),
            board_path=self.boards[item.board_brand],
            brand=item.board_brand,
            position=self.done_before + self._index + 1,
            total=self.total,
        )

    def submit(self, score: Any, publishable: Any, note: str = "") -> dict[str, Any]:
        """Validate, append one row, advance. Returns the row as written."""
        item = self.current
        if item is None:
            raise ValueError("this rater has rated every image in the set")
        row = {
            "rater_id": self.rater_id,
            "item_id": item.item_id,
            "score": normalize_score(score, needed=self.task.needs_score),
            "publishable": normalize_publishable(publishable),
            "note": (note or "").strip().replace("\n", " "),
            "app_mode": self.task.name,
            "order_index": self.done_before + self._index,
            "seconds": round(self._clock() - self._shown_at, 2),
            "rated_at": self._now().isoformat(timespec="seconds"),
        }
        append_rating(self.task.ratings_path, row)
        self._index += 1
        self._shown_at = self._clock()
        return row

    def progress(self) -> str:
        done = self.done_before + self._index
        return f"{done} of {self.total} rated" + ("  -  done, thank you" if self.finished else "")


def rater_view(session: RatingSession) -> RaterView | None:
    """Module-level alias, so a test can assert the blindness property directly."""
    return session.view()


# --------------------------------------------------------------------------- #
# Gradio UI


def load_session_items(task: RatingTask) -> list[RatingItem]:
    items = read_set(task.set_path)
    absent = [i for i in items if not Path(i.image_path).exists()]
    if absent:
        raise ValueError(
            f"{len(absent)} of {len(items)} images in {task.set_path} are missing (first: "
            f"{absent[0].image_path}). Render them before asking a rater to sit down."
        )
    return items


def build_ui(
    task: RatingTask,
    items: list[RatingItem],
    boards: dict[str, Path],
    *,
    stage_dir: Path = STAGE_DIR,
) -> Any:
    """Build the Gradio app. Imported lazily so the logic above needs no gradio."""
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover - exercised by `make setup`
        raise ValueError(
            "gradio is not installed; run `make setup` (it is in pyproject dependencies)"
        ) from exc

    def start(request: gr.Request):
        rater = (request.query_params.get("rater") or "").strip() if request else ""
        if not rater:
            return (
                None, None, "", "Open this app with `?rater=<your id>` in the URL.",
                gr.update(interactive=False), None,
            )
        session = RatingSession(items, rater, task, boards, stage_dir=stage_dir)
        return (*_render(session), session)

    def _render(session: RatingSession):
        view = session.view()
        if view is None:
            return None, None, "", f"{session.progress()}", gr.update(interactive=False)
        return (
            view.board_path, view.image_path, view.progress, session.progress(),
            gr.update(interactive=True),
        )

    def submit(session, score, publishable, note):
        if session is None:
            return (None, None, "", "No session: add `?rater=<your id>` to the URL.",
                    gr.update(interactive=False), None, "", 3, "no")
        try:
            session.submit(score, publishable, note)
        except ValueError as exc:
            return (*_render(session), session, str(exc), score, publishable)
        return (*_render(session), session, "", 3, "no")

    with gr.Blocks(title=f"BrandForge - {task.title}") as demo:
        state = gr.State(None)
        gr.Markdown(f"## {task.title}")
        status = gr.Markdown()
        with gr.Row():
            board = gr.Image(label="Brand board", height=640, show_download_button=False)
            image = gr.Image(label="Image to rate", height=640, show_download_button=False)
        position = gr.Markdown()
        if task.needs_score:
            gr.Markdown(RUBRIC)
        score = gr.Slider(*SCORE_RANGE, step=1, value=3, label="On-brand score",
                          visible=task.needs_score)
        publishable = gr.Radio(["no", "yes"], value="no", label="Publishable as is?")
        note = gr.Textbox(label="Note (optional)", lines=2)
        error = gr.Markdown()
        send = gr.Button("Submit and next", variant="primary", interactive=False)

        outputs = [board, image, position, status, send]
        demo.load(start, inputs=None, outputs=[*outputs, state])
        send.click(
            submit,
            inputs=[state, score, publishable, note],
            outputs=[*outputs, state, error, score, publishable],
        )
    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Human rating / spot-check app (docs/02 §3.6).")
    parser.add_argument("--mode", choices=sorted(TASKS), default="rating")
    parser.add_argument("--set", type=Path, help="override the set CSV")
    parser.add_argument("--out", type=Path, help="override the ratings CSV")
    parser.add_argument("--boards", type=Path, default=HUMAN_DIR)
    parser.add_argument("--stage", type=Path, default=STAGE_DIR,
                        help="where blinded image links are served from")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="public Gradio link, for remote raters")
    args = parser.parse_args(argv)

    task = TASKS[args.mode]
    if args.set:
        task = replace(task, set_path=args.set)
    if args.out:
        task = replace(task, ratings_path=args.out)

    try:
        items = load_session_items(task)
        brands = sorted({i.board_brand for i in items})
        boards = load_boards(brands, args.boards)
        raters = int((load_config(args.config).get("human") or {}).get("raters", 3))
        print(
            f"{task.title}: {len(items)} images, brands {brands}, {raters} raters expected.\n"
            f"Give each rater their own URL: http://localhost:{args.port}/?rater=r1 "
            f"(r2, r3, ...)\nRatings append to {task.ratings_path}"
        )
        demo = build_ui(task, items, boards, stage_dir=args.stage)
        demo.launch(
            server_port=args.port,
            share=args.share,
            allowed_paths=[str(Path(args.stage).resolve()), str(Path(args.boards).resolve())],
        )
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
