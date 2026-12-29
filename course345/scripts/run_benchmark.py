"""Run, resume or replay a benchmark from the repository root."""

import argparse
import inspect
import platform
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import split as protocol
from src.data.dataset import read_categories
from src.evaluation.benchmark import (
    SCALES, encode, file_hash, initialize, read_json, run_batches, select_samples, summarize,
)
from src.evaluation.evaluator import validate_eval_split
from src.models.dummy import RandomClassifier
from src.models.geometry_lr import geometry_preprocessing, load_geometry_lr
from src.policies.baselines import DEFAULT_PATIENCE, DEFAULT_THRESHOLD, confidence, fixed, stability, wait


def load_random(categories, checkpoint, device, seed):
    if checkpoint or device != "cpu":
        raise ValueError("RandomClassifier uses CPU and takes no checkpoint")
    return RandomClassifier(categories, seed)


MODELS = {
    "random": (load_random, {"input": "raw_xy", "dtype": "float32"}),
    "geometry_lr": (load_geometry_lr, geometry_preprocessing),
}
POLICIES = {
    "wait": lambda options: {"wait": wait},
    "fixed": lambda options: {f"fixed({budget})": fixed(budget) for budget in options["budgets"]},
    "confidence": lambda options: {"confidence": confidence(options["threshold"])},
    "stability": lambda options: {"stability": stability(options["patience"])},
}
DEFAULTS = {
    "model": "random", "checkpoint": None, "split": "val", "frozen": False,
    "samples_per_class": SCALES["debug"], "seed": 42, "model_seed": 42, "policy_seed": 42,
    "budgets": [],
    "policy": "confidence", "threshold": DEFAULT_THRESHOLD, "patience": DEFAULT_PATIENCE, "batch_size": 128,
    "device": "cpu", "cache": False, "replay": None, "case_id": None,
    "case_filter": None, "plots": True, "compare": [],
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS,
        epilog=f"Default: random on CPU, val, debug, confidence > {DEFAULT_THRESHOLD}. "
               "Use --cache for all prefix probabilities and --replay RUN to change policies. "
               "A case filter also computes post-stop predictions for offline inspection.",
    )
    parser.add_argument("--model", type=str.lower, choices=MODELS)
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", choices=["val", "test"])
    parser.add_argument("--frozen", action="store_true", help="Confirm final frozen settings for test")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--scale", type=str.lower, choices=SCALES,
                      help=", ".join(f"{name}={count}" for name, count in SCALES.items()) + " per class")
    size.add_argument("--samples-per-class", "--samples_per_class", type=int)
    parser.add_argument("--seed", type=int, help=f"Sampling seed only, split seed stays {protocol.SPLIT_SEED}")
    parser.add_argument("--model-seed", "--model_seed", type=int)
    parser.add_argument("--policy-seed", "--policy_seed", type=int,
                        help="Recorded for stochastic policies. Current policies are deterministic")
    parser.add_argument("--policy", choices=POLICIES, help="Evaluate one stopping policy (default: confidence)")
    parser.add_argument("--budgets", "--budget", type=int, nargs="+", metavar="K",
                        help="Fixed policy only: one or more positive stroke counts")
    parser.add_argument("--modes", type=str.lower, nargs="+", choices=["full", "fixed", "dynamic"],
                        help=argparse.SUPPRESS)
    parser.add_argument("--threshold", type=float,
                        help=f"Stop when max probability exceeds this value (default {DEFAULT_THRESHOLD})")
    parser.add_argument("--patience", type=int, help="Number of consecutive matching predictions")
    parser.add_argument("--batch-size", "--batch_size", type=int)
    parser.add_argument("--device", type=str.lower, choices=["cpu", "cuda"])
    parser.add_argument("--output-dir", "--output_dir", type=Path, help="Parent for a unique run directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="Existing run directory")
    source.add_argument("--config", type=Path, help="Reproduce a saved config.json as a new run")
    parser.add_argument("--cache", action="store_true", help="Store every prefix probability vector")
    parser.add_argument("--replay", help="Completed cached run to replay on CPU")
    parser.add_argument("--compare", nargs="+", help="Previous run directories to overlay")
    parser.add_argument("--no-plots", dest="plots", action="store_false")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--case-id", "--case_id", help="Selected drawing ID for the trace plot")
    cases.add_argument("--case-filter", choices=["early_correct", "premature_error", "corrected"])
    args = vars(parser.parse_args(argv))
    if "scale" in args:
        args["samples_per_class"] = SCALES[args.pop("scale")]
    modes = args.pop("modes", None)
    if modes:
        if "policy" not in args:
            if len(set(modes)) != 1:
                parser.error("Choose one --policy from " + ", ".join(POLICIES))
            args["policy"] = {"full": "wait", "fixed": "fixed", "dynamic": "confidence"}[modes[0]]
        if args["policy"] != "fixed":
            args.pop("budgets", None)
        print(f"Legacy --modes ignored. Running only --policy {args['policy']}.", file=sys.stderr)
    return args


def make_policy(options, *, legacy=False):
    if "modes" in options and "dynamic" not in options["modes"]:
        return {}
    policy = options["policy"]
    if legacy and policy == "confidence":
        return {policy: confidence(options["threshold"], inclusive=True)}
    return POLICIES[policy](options)


def resolve_options(args, saved=None):
    options = DEFAULTS.copy()
    if saved:
        options.update(saved["options"])
    elif args.get("replay"):
        source = read_json(Path(args["replay"]) / "config.json")["options"]
        for field in ("model", "checkpoint", "model_seed", "split", "samples_per_class", "seed",
                      "policy_seed"):
            options[field] = source[field]
        if "policy" not in args and "budgets" not in args:
            modes = source.get("modes", ())
            if modes and "dynamic" not in modes:
                options["policy"] = "fixed" if "fixed" in modes else "wait"
            else:
                for field in ("policy", "threshold", "patience"):
                    options[field] = source[field]
            if options["policy"] == "fixed":
                options["budgets"] = source["budgets"]
    options.update(args)
    if options["replay"]:
        options["replay"] = str(Path(options["replay"]).resolve())
    elif options["checkpoint"]:
        options["checkpoint"] = str(Path(options["checkpoint"]).resolve())
    options["compare"] = [str(Path(path).resolve()) for path in options["compare"]]
    if "modes" in options:
        if options["case_filter"] and "dynamic" not in options["modes"]:
            raise ValueError("--case-filter requires a stopping policy")
    else:
        if "budgets" in args and "policy" not in args and not saved:
            options["policy"] = "fixed"
        if options["policy"] == "fixed" and not options["budgets"]:
            raise ValueError("Specify a stroke count, e.g. --policy fixed --budget 3")
        if options["policy"] != "fixed" and options["budgets"]:
            raise ValueError("--budgets only applies to --policy fixed")
    options["budgets"] = sorted(set(options["budgets"]))
    validate_eval_split(options["split"], options["frozen"])
    if not 1 <= options["samples_per_class"] <= SCALES["full"]:
        raise ValueError(f"samples_per_class must be between 1 and {SCALES['full']}")
    if min(options["batch_size"], options["patience"], *options["budgets"]) <= 0:
        raise ValueError("Batch size, patience and budgets must be positive")
    if not 0 <= options["threshold"] <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    if options["replay"] and options["device"] != "cpu":
        raise ValueError("Replay uses CPU")
    return options


def progress_line(done, total, timing):
    width = max(1, min(100, shutil.get_terminal_size().columns - 1))
    status = f"{done / total:6.1%} {done}/{total}"
    if len(status) + len(timing) + 10 <= width:
        status += f" | {timing}"
    size = width - len(status) - 3
    if size < 4:
        return status[:width].ljust(width)
    filled = size * done // total
    return f"[{'#' * filled}{'-' * (size - filled)}] {status}"


def run(args):
    started = perf_counter()
    args = args.copy()
    resume = args.pop("resume", None)
    config_file = args.pop("config", None)
    parent = args.pop("output_dir", Path("outputs/benchmarks"))
    if resume:
        config_file = resume / "config.json"
    expected = read_json(config_file) if config_file else None
    options = resolve_options(args, expected)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = resume or parent / f"{stamp}-{options['model']}-{options['split']}"
    archive = Path("data") / protocol.ARCHIVE_PATH
    split_path = Path("data") / protocol.SPLIT_PATH
    factory, preprocessing = MODELS[options["model"]]
    checkpoint = options["checkpoint"]
    if callable(preprocessing):
        if options["replay"] and checkpoint and not Path(checkpoint).is_file():
            # Team members can replay a shared probability cache without the weights.
            preprocessing = read_json(Path(options["replay"]) / "config.json")["preprocessing"]
        else:
            preprocessing = preprocessing(checkpoint)
    archive_hash = protocol.verify_archive(archive)
    categories = read_categories(archive)
    config = {
        "version": 1, "options": options, "categories": list(categories), "split_seed": protocol.SPLIT_SEED,
        "split_sha256": protocol.SPLIT_SHA256, "archive_sha256": archive_hash,
        "group_duplicates": protocol.GROUP_DUPLICATES, "split_ratios": list(protocol.SPLIT_RATIOS),
        "preprocessing": preprocessing,
        "python": platform.python_version(), "numpy": np.__version__,
        "sample_count": len(categories) * options["samples_per_class"],
    }
    legacy = expected is not None and "confidence_operator" not in expected
    if options["policy"] == "confidence" and not legacy:
        config["confidence_operator"] = ">"
    print(f"Run {directory} | selecting {config['sample_count']} {options['split']} drawings", flush=True)
    samples = select_samples(
        archive, split_path, categories, options["split"], options["samples_per_class"],
        options["seed"], options["frozen"],
    )
    config["samples_sha256"] = sha256(encode(list(samples)).encode()).hexdigest()
    if options["case_id"] is not None and options["case_id"] not in samples:
        raise ValueError("--case-id must be in the selected cohort")
    if options["replay"]:
        origin = Path(options["replay"])
        original = read_json(origin / "config.json")
        config["model_code_sha256"] = original["model_code_sha256"]
        config["checkpoint_sha256"] = original["checkpoint_sha256"]
        if checkpoint and (Path(checkpoint).is_file() or checkpoint != original["options"]["checkpoint"]):
            config["checkpoint_sha256"] = file_hash(checkpoint)
        for field in ("model", "model_seed", "split", "seed", "samples_per_class"):
            if original["options"][field] != options[field]:
                raise ValueError(f"Replay mismatch: {field}")
        for field in ("version", "checkpoint_sha256", "preprocessing", "categories",
                      "archive_sha256", "split_sha256", "samples_sha256"):
            if original[field] != config[field]:
                raise ValueError(f"Replay mismatch: {field}")
        if not original["options"]["cache"] or initialize(origin, original, samples, True) != len(samples):
            raise ValueError("Replay requires a complete run with --cache")
        model = None
    else:
        config["checkpoint_sha256"] = file_hash(checkpoint) if checkpoint else None
        model = factory(categories, checkpoint, options["device"], options["model_seed"])
        if tuple(model.categories) != categories:
            raise ValueError("Model probability columns must follow categories.txt")
        config["model_code_sha256"] = file_hash(inspect.getfile(type(model)))
    if expected and config != expected:
        raise ValueError("Saved experiment mismatch. Use the original settings and inputs")
    completed = initialize(directory, config, samples, bool(resume))
    with (directory / "run.log").open("a", encoding="utf-8") as output:
        total = len(samples)
        interactive = sys.stdout.isatty()

        def log(message, *, show=True):
            if show:
                print(message, flush=True)
            print(datetime.now(timezone.utc).isoformat(), message, file=output, flush=True)

        def progress(done, speed):
            timing = f"{speed:.1f}/s | ETA {(total - done) / speed:.1f}s"
            log(f"{done}/{total} drawings | {timing}", show=not interactive and done == total)
            if interactive:
                print("\r" + progress_line(done, total, timing), end="", flush=True)

        log(f"Starting at {completed}/{total} | {options['device']}")
        start = perf_counter()
        try:
            try:
                policies = make_policy(options, legacy=legacy)
                run_batches(directory, config, samples, model, policies, completed, progress)
            finally:
                if interactive and completed < total:
                    print(flush=True)
            results, cases = summarize(directory, config)
            log(f"Evaluation complete in {perf_counter() - start:.2f}s this session")
            for name, stats in sorted(results.items(), key=lambda item: item[1]["average_strokes"]):
                log(f"{name} | top1 {stats['top1_accuracy']:.4%} | top5 {stats['top5_accuracy']:.4%}"
                    f" | strokes {stats['average_strokes']:.4f} | saved {stats['stroke_saving_rate']:.2%}")
            if options["plots"]:
                from src.evaluation.plots import plot_run

                plot_run(directory, config, samples, results, cases, log)
            log(f"Total session time including selection and plots: {perf_counter() - started:.2f}s")
        except KeyboardInterrupt:
            log(f"Interrupted. Resume with --resume \"{directory}\"")
            raise
        except Exception as error:
            log(f"Failed: {error}")
            raise
    return directory


if __name__ == "__main__":
    try:
        run(parse_args())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, sqlite3.Error) as error:
        sys.exit(str(error))
