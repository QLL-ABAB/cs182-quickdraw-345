"""Train multinomial logistic regression on complete training drawings only."""

import argparse
import sys
import tomllib
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import split
from src.data.dataset import build_label_map, iter_sketches, read_categories
from src.models.geometry_lr import FEATURE_NAMES, geometry_features

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "geometry_lr.toml"


def sample_train(sketches, train_ids, count, seed):
    """The dataset iterator yields consecutive classes. Buffer just one class."""
    training = (sample for sample in sketches if sample.drawing_id in train_ids)
    for category, group in groupby(training, key=attrgetter("category")):
        candidates = sorted(group, key=attrgetter("drawing_id"))
        if not 1 <= count <= len(candidates):
            raise ValueError(f"Invalid training count {count} for {category}")
        sampler = Random(f"geometry_lr:{seed}:{category}")
        yield from sampler.sample(candidates, count)


def training_data(archive, categories, count, seed, *, mode="prefix"):
    labels = build_label_map(categories)
    train_ids = set(split.read_split_ids()["train"])
    samples = sample_train(iter_sketches(archive, categories), train_ids, count, seed)
    size = len(labels) * count
    features = np.empty((size, len(FEATURE_NAMES)))
    targets = np.empty(size, dtype=np.int64)
    ids = []
    for index, sketch in enumerate(samples):
        features[index] = geometry_features(sketch.strokes, mode=mode)
        targets[index] = labels[sketch.category]
        ids.append(sketch.drawing_id)
        if len(ids) % (50 * count) == 0:
            print(f"Extracted {len(ids)}/{size}", flush=True)
    if len(set(ids)) != size or not np.all(np.bincount(targets, minlength=len(labels)) == count):
        raise ValueError("Incomplete or unbalanced training cohort")
    return features, targets, ids


def parse_args(argv=None):
    config = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config.add_argument("--config", type=Path, help="Optional TOML overrides for configs/geometry_lr.toml")
    options, _ = config.parse_known_args(argv)
    try:
        defaults = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
        if options.config:
            defaults.update(tomllib.loads(options.config.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError) as error:
        config.error(str(error))

    parser = argparse.ArgumentParser(description=__doc__, parents=[config], allow_abbrev=False,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--samples-per-class", type=int, help="Training drawings per class")
    parser.add_argument("--seed", type=int, help="Training sample and solver seed")
    parser.add_argument("--coordinate-mode", help="Normalize by prefix or fixed canvas")
    parser.add_argument("--C", "--c", type=float, help="Inverse L2 regularization strength")
    parser.add_argument("--solver", help="Optimizer: lbfgs, newton-cg, sag or saga")
    parser.add_argument("--max-iter", type=int, help="Maximum solver iterations")
    parser.add_argument("--tol", type=float, help="Solver convergence tolerance")
    parser.add_argument("--threads", type=int, help="CPU thread limit")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/geometry_lr.npz"),
                        help="New output file for weights and training settings")
    keys = vars(parser.parse_args([])).keys() - {"config", "checkpoint"}
    if defaults.keys() != keys:
        parser.error(f"Unexpected or missing TOML keys: {sorted(defaults.keys() ^ keys)}")
    # String defaults go through the same argparse type conversions as CLI overrides.
    parser.set_defaults(**{key: str(value) for key, value in defaults.items()})
    args = parser.parse_args(argv)
    if not 1 <= args.samples_per_class <= 1400:
        parser.error("--samples-per-class must be between 1 and 1400")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.coordinate_mode not in ("prefix", "fixed"):
        parser.error("--coordinate-mode must be prefix or fixed")
    if args.solver not in ("lbfgs", "newton-cg", "sag", "saga"):
        parser.error("--solver must be lbfgs, newton-cg, sag or saga")
    if not (0 < args.C < np.inf and 0 < args.tol < np.inf):
        parser.error("--C and --tol must be finite and positive")
    if args.max_iter < 1 or args.threads < 1:
        parser.error("--max-iter and --threads must be positive")
    if args.checkpoint.exists() or args.checkpoint.suffix != ".npz":
        parser.error("Specify a new .npz path with --checkpoint")
    return args


def main(argv=None):
    args = parse_args(argv)
    print(f"Training {args.coordinate_mode} | samples/class={args.samples_per_class} seed={args.seed} "
          f"| solver={args.solver} C={args.C} max_iter={args.max_iter} tol={args.tol} threads={args.threads}",
          flush=True)

    start = perf_counter()
    archive = Path("data") / split.ARCHIVE_PATH
    split.verify_archive(archive)
    categories = read_categories(archive)
    features, targets, ids = training_data(
        archive, categories, args.samples_per_class, args.seed, mode=args.coordinate_mode,
    )
    fit_start = perf_counter()
    print(f"Train matrix {features.shape} ready in {fit_start - start:.2f}s", flush=True)
    scaler = StandardScaler()
    model = LogisticRegression(C=args.C, solver=args.solver, max_iter=args.max_iter,
                               tol=args.tol, random_state=args.seed)
    with threadpool_limits(limits=args.threads):
        model.fit(scaler.fit_transform(features), targets)
    fit_seconds = perf_counter() - fit_start
    if not np.array_equal(model.classes_, np.arange(len(categories))):
        raise ValueError("Training labels do not match categories.txt")
    print(f"Fit {fit_seconds:.2f}s, iterations {model.n_iter_.max()}", flush=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("xb") as output:
        np.savez_compressed(
            output, categories=categories, features=FEATURE_NAMES, mean=scaler.mean_, scale=scaler.scale_,
            weight=model.coef_, bias=model.intercept_, train_ids=ids, targets=targets,
            coordinate_mode=args.coordinate_mode, samples_per_class=args.samples_per_class,
            seed=args.seed, split_sha256=split.SPLIT_SHA256,
            sklearn_version=sklearn.__version__, solver=model.solver, C=model.C, tol=model.tol,
            max_iter=model.max_iter, threads=args.threads, iterations=model.n_iter_.max(),
        )
    print(f"Saved {args.checkpoint} in {perf_counter() - start:.2f}s total")


if __name__ == "__main__":
    main()
