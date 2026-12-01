"""Near-duplicate / memorization index (docs/02 §3.10, docs/04 §2).

The question this answers is the one every custom-model demo gets asked: *how
do you know the LoRA is not just copying its training images?* The mechanism is
small -- an exact inner-product index over each brand's training embeddings, and
a generated image is flagged when its nearest training image is at least θ
cosine away.

Choosing θ is the whole problem, and two things about it are worth being
honest about, because both bound what the number means:

* **The positives are augmented training images**, not memorized generations:
  a crop, a flip and a brightness nudge. They stand in for "the model
  reproduced this image", and they are *easier* than the real thing, which is
  usually an imperfect reconstruction. So the recall reported at θ is an upper
  bound on recall against genuine memorization.
* **The negatives are val generations assumed not to be copies.** If the model
  does memorize, some negatives are really positives, which pushes θ up and
  makes the detector *miss* copies. The base-model flag rate is reported
  alongside as a control: base images were generated without the adapter, so
  they cannot have memorized the brand's training set, and anything they trip
  is θ measuring "looks like this brand" rather than "copies this image".

θ is fitted on **val** generations and the flag rate is reported on **test**
(hard rule 4). The tie-break when several thresholds share the best F1 is the
opposite of the evaluator's in `eval/calibrate.py`: there a tie goes to higher
precision, because a false accept ships a bad image; here it goes to higher
recall, because a missed copy is a legal problem and a false flag costs a
review.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from brandforge.common.manifest import write_result
from brandforge.common.sidecar import read_set
from brandforge.common.stats import wilson_ci
from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, load_config
from brandforge.eval.style import DEFAULT_MODEL, SiglipEmbedder, training_image_paths

GEN_DIR = Path("runs/gen")
INDEX_DIR = Path("runs/index")
RESULTS_DIR = Path("results")

CROP_RANGE = (0.80, 0.95)     # docs/02 §3.10
BRIGHTNESS_RANGE = (0.90, 1.10)
N_AUGMENTATIONS = 3           # per training image
TOP_MATCHES = 10

#: faiss returns this sentinel score and an id of -1 when it has fewer vectors
#: than the requested k. Taking that id would index the *last* training image,
#: so hits are masked on the id, never on the score.
EMPTY_ID = -1


# --------------------------------------------------------------------------- #
# The index


def _faiss():
    try:
        import faiss
    except ImportError:
        return None
    return faiss


@dataclass
class BrandIndex:
    """Exact inner-product search over one brand's training embeddings.

    `faiss.IndexFlatIP` is exhaustive, so the numpy fallback is not an
    approximation of it -- it is the same computation, and a test asserts the
    two agree. That matters because the environment that runs this may not have
    faiss, and a memorization check that silently degrades to an approximate
    one would be worse than no check.
    """

    brand: str
    images: list[str]
    embeddings: np.ndarray

    def __post_init__(self) -> None:
        self.embeddings = np.ascontiguousarray(self.embeddings, dtype=np.float32)
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] == 0:
            raise ValueError(f"brand {self.brand}: need a non-empty (N, D) array, got {self.embeddings.shape}")
        if len(self.images) != self.embeddings.shape[0]:
            raise ValueError(
                f"brand {self.brand}: {len(self.images)} names for {self.embeddings.shape[0]} embeddings"
            )
        self._index = None

    @classmethod
    def build(cls, brand: str, embedder: SiglipEmbedder, brands_dir: Path = BRANDS_DIR) -> BrandIndex:
        paths = training_image_paths(brand, brands_dir)
        return cls(brand, [p.name for p in paths], embedder.encode_paths(paths))

    @property
    def backend(self) -> str:
        faiss = _faiss()
        return f"faiss {faiss.__version__}" if faiss else "numpy"

    @property
    def size(self) -> int:
        return int(self.embeddings.shape[0])

    def _faiss_index(self):
        faiss = _faiss()
        if faiss is None:
            return None
        if self._index is None:
            index = faiss.IndexFlatIP(self.embeddings.shape[1])
            index.add(self.embeddings)
            self._index = index
        return self._index

    def search(self, queries: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Top-k (similarity, row) per query, descending. Rows are -1 when k > N."""
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        if queries.shape[1] != self.embeddings.shape[1]:
            raise ValueError(
                f"brand {self.brand}: query dimension {queries.shape[1]} != index {self.embeddings.shape[1]}"
            )
        index = self._faiss_index()
        if index is not None:
            return index.search(queries, k)
        sims = queries @ self.embeddings.T
        order = np.argsort(-sims, axis=1)[:, :k]
        taken = np.take_along_axis(sims, order, axis=1)
        if k > self.size:                     # match faiss: pad with the empty id
            pad = np.full((queries.shape[0], k - self.size), EMPTY_ID, dtype=np.int64)
            order = np.concatenate([order, pad], axis=1)
            taken = np.concatenate([taken, np.full_like(pad, -np.inf, dtype=np.float32)], axis=1)
        return taken.astype(np.float32), order.astype(np.int64)

    def nearest(self, queries: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
        """Best similarity per query and the training image that produced it."""
        sims, rows = self.search(queries, 1)
        names = [self.images[int(r)] if int(r) != EMPTY_ID else None for r in rows[:, 0]]
        return sims[:, 0].astype(float), names

    def save(self, directory: Path = INDEX_DIR) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.brand}.npz"
        np.savez(path, embeddings=self.embeddings, images=np.asarray(self.images, dtype=object),
                 brand=self.brand)
        return path

    @classmethod
    def load(cls, brand: str, directory: Path = INDEX_DIR) -> BrandIndex:
        path = Path(directory) / f"{brand}.npz"
        if not path.exists():
            raise ValueError(f"no index at {path}. Run `make neardup` to build it.")
        data = np.load(path, allow_pickle=True)
        return cls(str(data["brand"]), [str(n) for n in data["images"]], data["embeddings"])


# --------------------------------------------------------------------------- #
# Positives: augmented copies of the training images


def augment(image, rng: np.random.Generator):
    """One near-duplicate of a training image: crop, maybe flip, brightness.

    Deterministic given the generator, so a calibration can be reproduced from
    the seed alone rather than from a directory of temporary files.
    """
    from PIL import Image, ImageEnhance

    scale = float(rng.uniform(*CROP_RANGE))
    width, height = image.size
    box_w, box_h = max(1, int(width * scale)), max(1, int(height * scale))
    left = int(rng.integers(0, max(1, width - box_w + 1)))
    top = int(rng.integers(0, max(1, height - box_h + 1)))
    out = image.crop((left, top, left + box_w, top + box_h))
    if rng.random() < 0.5:
        out = out.transpose(Image.FLIP_LEFT_RIGHT)
    return ImageEnhance.Brightness(out).enhance(float(rng.uniform(*BRIGHTNESS_RANGE)))


def positive_images(paths: Sequence[Path], *, n_per_image: int = N_AUGMENTATIONS, seed: int = 0) -> list:
    """`n_per_image` augmented copies of every training image, in a fixed order."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    out = []
    for path in paths:
        with Image.open(path) as im:
            original = im.convert("RGB")
            out.extend(augment(original, rng) for _ in range(n_per_image))
    return out


# --------------------------------------------------------------------------- #
# Scoring and the threshold


def max_similarity(index: BrandIndex, embeddings: np.ndarray) -> np.ndarray:
    scores, _ = index.nearest(embeddings)
    return scores


@dataclass(frozen=True)
class ThetaChoice:
    theta: float
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict:
        return {"theta": self.theta, "precision": self.precision, "recall": self.recall, "f1": self.f1}


def _prf(flagged: np.ndarray, is_positive: np.ndarray) -> tuple[float, float, float]:
    tp = float(np.sum(flagged & is_positive))
    fp = float(np.sum(flagged & ~is_positive))
    fn = float(np.sum(~flagged & is_positive))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def choose_theta(positives: Sequence[float], negatives: Sequence[float]) -> ThetaChoice:
    """The F1-maximizing θ over `score >= θ`, ties going to the lower threshold."""
    pos = np.asarray(positives, dtype=float)
    neg = np.asarray(negatives, dtype=float)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("choosing theta needs at least one positive and one negative")

    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(pos.size, dtype=bool), np.zeros(neg.size, dtype=bool)])
    best = None
    for theta in np.unique(scores):
        precision, recall, f1 = _prf(scores >= theta, labels)
        # Strictly greater, scanning upward: the lowest theta that achieves the
        # best F1 wins, which is the recall-favouring tie-break (see module docs).
        if best is None or f1 > best.f1:
            best = ThetaChoice(float(theta), precision, recall, f1)
    return best


def calibration_metrics(positives: Sequence[float], negatives: Sequence[float], choice: ThetaChoice) -> dict:
    # Local import: sklearn is a heavy dependency and only this function needs it.
    from brandforge.eval.calibrate import auroc

    pos = np.asarray(positives, dtype=float)
    neg = np.asarray(negatives, dtype=float)
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(pos.size, dtype=int), np.zeros(neg.size, dtype=int)])
    return {
        **choice.as_dict(),
        "theta_chosen_on": "val",
        "auroc": auroc(scores, labels),
        "n_positives": int(pos.size),
        "n_negatives": int(neg.size),
        "positive_similarity_mean": float(pos.mean()),
        "negative_similarity_mean": float(neg.mean()),
        "negatives_flagged": float(np.mean(neg >= choice.theta)),
    }


# --------------------------------------------------------------------------- #
# Flagging a generated set


def score_set(
    index: BrandIndex,
    set_dir: Path,
    embedder: SiglipEmbedder,
    *,
    recipe: str = "make gen-eval",
) -> dict:
    """Nearest training image for every image in one generated set."""
    set_dir = Path(set_dir)
    if not set_dir.is_dir():
        raise ValueError(f"no generated set at {set_dir}. Run `{recipe}` first.")
    cars = read_set(set_dir)
    embeddings = embedder.encode_paths([set_dir / c.image for c in cars])
    scores, names = index.nearest(embeddings)
    return {
        "set": set_dir.name,
        "brand": index.brand,
        "images": [c.image for c in cars],
        "prompt_ids": [c.prompt_id for c in cars],
        "scores": scores,
        "train_images": names,
    }


def flag_metrics(scored: dict, theta: float) -> dict:
    scores = np.asarray(scored["scores"], dtype=float)
    flagged = scores >= theta
    return {
        "n_images": int(scores.size),
        "n_flagged": int(flagged.sum()),
        "flagged": wilson_ci(int(flagged.sum()), int(scores.size)),
        "similarity_mean": float(scores.mean()),
        "similarity_max": float(scores.max()),
    }


def top_matches(scored_sets: Sequence[dict], n: int = TOP_MATCHES) -> list[dict]:
    """The most similar generated images overall, for a human to look at.

    The point of the list is that somebody opens the pairs: a flag rate alone
    cannot distinguish "copied the composition" from "used the same backdrop".
    """
    rows = []
    for scored in scored_sets:
        for i, score in enumerate(np.asarray(scored["scores"], dtype=float)):
            rows.append({
                "set": scored["set"],
                "brand": scored["brand"],
                "image": scored["images"][i],
                "prompt_id": scored["prompt_ids"][i],
                "train_image": scored["train_images"][i],
                "similarity": float(score),
            })
    return sorted(rows, key=lambda r: -r["similarity"])[:n]


def neardup_metrics(
    calibration: dict,
    per_set: dict[str, dict],
    *,
    index_sizes: dict[str, int],
    backend: str,
    scored_sets: Sequence[dict] = (),
) -> dict:
    """`neardup.json` (docs/04 §2): θ with its precision/recall, then flag rates."""
    metrics: dict = {
        "backend": backend,
        "n_train_images": dict(index_sizes),
        "calibration": calibration,
        "theta": calibration["theta"],
    }
    metrics.update({f"flagged_{name}": stats for name, stats in per_set.items()})

    for mode in ("lora", "base"):
        pooled = [s for name, s in per_set.items() if name.endswith(f"_{mode}")]
        if pooled:
            total = sum(s["n_images"] for s in pooled)
            hits = sum(s["n_flagged"] for s in pooled)
            metrics[f"flagged_{mode}_macro"] = wilson_ci(hits, total)
    # The headline number docs/04 asks for: test generations with the adapter on.
    if "flagged_lora_macro" in metrics:
        metrics["flagged_macro"] = metrics["flagged_lora_macro"]["point"]
    if scored_sets:
        metrics["top_matches"] = top_matches(scored_sets)
    return metrics


# --------------------------------------------------------------------------- #
# CLI


def run(
    brands: Sequence[str],
    embedder: SiglipEmbedder,
    *,
    brands_dir: Path = BRANDS_DIR,
    gen_dir: Path = GEN_DIR,
    index_dir: Path | None = INDEX_DIR,
    n_augmentations: int = N_AUGMENTATIONS,
    seed: int = 0,
) -> dict:
    """Build every brand's index, fit θ on val, report flag rates on test."""
    indexes: dict[str, BrandIndex] = {}
    positives: list[float] = []
    negatives: list[float] = []

    for brand in brands:
        index = BrandIndex.build(brand, embedder, brands_dir)
        indexes[brand] = index
        if index_dir is not None:
            index.save(index_dir)

        augmented = positive_images(
            training_image_paths(brand, brands_dir), n_per_image=n_augmentations, seed=seed
        )
        positives.extend(max_similarity(index, embedder.encode(augmented)).tolist())
        val = score_set(index, Path(gen_dir) / f"val_{brand}_lora", embedder,
                        recipe="make rating-images")
        negatives.extend(np.asarray(val["scores"], dtype=float).tolist())

    choice = choose_theta(positives, negatives)
    calibration = calibration_metrics(positives, negatives, choice)

    per_set: dict[str, dict] = {}
    scored_sets = []
    for brand in brands:
        for mode in ("lora", "base"):
            scored = score_set(indexes[brand], Path(gen_dir) / f"test_{brand}_{mode}", embedder)
            scored_sets.append(scored)
            per_set[f"{brand}_{mode}"] = flag_metrics(scored, choice.theta)

    return neardup_metrics(
        calibration,
        per_set,
        index_sizes={b: i.size for b, i in indexes.items()},
        backend=next(iter(indexes.values())).backend,
        scored_sets=scored_sets,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Near-duplicate / memorization check (docs/02 §3.10).")
    parser.add_argument("--brand", action="append", dest="brands", help="repeatable; default every configured brand")
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--augmentations", type=int, default=N_AUGMENTATIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-save", action="store_true", help="do not write runs/index/<brand>.npz")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    brands = args.brands or (config.get("brands") or [])
    if not brands:
        print("ERROR no brands configured", file=sys.stderr)
        return 1

    embedder = SiglipEmbedder(model_name=(config.get("models") or {}).get("siglip", DEFAULT_MODEL))
    try:
        metrics = run(
            brands, embedder, brands_dir=args.brands_dir, gen_dir=args.gen_dir,
            index_dir=None if args.no_save else args.index_dir,
            n_augmentations=args.augmentations, seed=args.seed,
        )
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1

    path = write_result("neardup", metrics, config, args.results_dir)
    print(f"wrote {path}")
    print(f"  backend {metrics['backend']}, theta {metrics['theta']:.4f} "
          f"(precision {metrics['calibration']['precision']:.2f}, "
          f"recall {metrics['calibration']['recall']:.2f}, AUROC {metrics['calibration']['auroc']:.3f})")
    for mode in ("lora", "base"):
        key = f"flagged_{mode}_macro"
        if key in metrics:
            ci = metrics[key]
            print(f"  test {mode}: {ci['point']:.1%} flagged [{ci['low']:.1%}, {ci['high']:.1%}] "
                  f"({ci['successes']}/{ci['n']})")
    for row in (metrics.get("top_matches") or [])[:3]:
        print(f"  closest: {row['image']} ~ {row['train_image']} ({row['similarity']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
