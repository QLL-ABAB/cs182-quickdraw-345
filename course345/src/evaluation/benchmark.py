"""Stratified benchmark cohorts and transactional, replayable evaluation batches."""

import gzip
import json
import re
import sqlite3
from contextlib import closing, nullcontext
from hashlib import file_digest, sha256
from pathlib import Path
from random import Random
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from ..data.dataset import _parse_sketch, build_label_map
from ..data.split import read_split_ids
from .evaluator import score_batch, validate_eval_split
from .interfaces import validate_probabilities
from .metrics import MetricAccumulator

SCALES = {"debug": 2, "pilot": 30, "full": 300}
ID_PATTERN = re.compile(rb'"key_id"\s*:\s*"?([0-9]+)')


def file_hash(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_bytes())


def select_samples(archive, split_path, categories, split, count, seed, frozen=False):
    """Rank each class once, then interleave equal ranks in manifest order."""
    validate_eval_split(split, frozen)
    selected = set(read_split_ids(split_path)[split])
    groups = []
    with ZipFile(archive) as bundle:
        for name in categories:
            rows = {}
            with bundle.open(name + ".ndjson.gz") as member, gzip.open(member) as stream:
                for line in stream:
                    match = ID_PATTERN.search(line)
                    key = match[1].decode() if match else str(json.loads(line)["key_id"])
                    if key in selected:
                        rows[key] = line
                        selected.remove(key)
            if len(rows) != SCALES["full"] or not 1 <= count <= len(rows):
                raise ValueError(f"Invalid {split} count for {name}: {len(rows)}, requested {count}")
            keys = sorted(rows)
            Random(f"benchmark:{seed}:{name}").shuffle(keys)
            groups.append([(key, name, rows[key]) for key in keys[:count]])
    if selected:
        raise ValueError("Some split IDs were not found")
    return {key: (name, line) for rank in zip(*groups) for key, name, line in rank}


def decode_sample(samples, key):
    name, line = samples[key]
    sketch = _parse_sketch(line, name)
    if sketch.drawing_id != key:
        raise ValueError("Drawing ID mismatch")
    return sketch


def initialize(directory, config, samples, resume):
    ids = list(samples)
    if resume:
        if read_json(directory / "config.json") != config or read_json(directory / "samples.json") != ids:
            raise ValueError("Resume configuration or sample order mismatch")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / ".gitignore").write_text("*\n", encoding="utf-8")
        write_json(directory / "config.json", config)
        write_json(directory / "samples.json", ids)
    fingerprint = sha256(encode([config, ids]).encode()).hexdigest()
    location = (directory / "run.sqlite3").resolve().as_uri()
    access = "ro" if resume else "rwc"
    with closing(sqlite3.connect(f"{location}?mode={access}", uri=True)) as database, database:
        if not resume:
            database.execute("CREATE TABLE metadata (fingerprint TEXT)")
            database.execute("INSERT INTO metadata VALUES (?)", (fingerprint,))
            database.execute("""CREATE TABLE drawings (
                position INTEGER PRIMARY KEY, id TEXT UNIQUE, target INTEGER, total INTEGER,
                decisions TEXT, timeline TEXT, probabilities BLOB, checksum TEXT)""")
        if database.execute("SELECT fingerprint FROM metadata").fetchone() != (fingerprint,):
            raise ValueError("Experiment metadata or sample fingerprint mismatch")
        completed = database.execute("SELECT position, id FROM drawings ORDER BY position").fetchall()
        if completed != list(enumerate(ids[:len(completed)])):
            raise ValueError("Checkpoint contains out-of-order or missing samples")
    return len(completed)


def read_cache(database, batch, labels):
    cached = {}
    for sketch in batch:
        row = database.execute(
            "SELECT target, total, probabilities, checksum FROM drawings WHERE id=?",
            (sketch.drawing_id,),
        ).fetchone()
        if not row or row[:2] != (labels[sketch.category], sketch.num_strokes):
            raise ValueError(f"Cache sample mismatch: {sketch.drawing_id}")
        blob, checksum = row[2:]
        if blob is None or sha256(blob).hexdigest() != checksum:
            raise ValueError(f"Missing or corrupt predictions: {sketch.drawing_id}")
        scores = np.frombuffer(blob, dtype="<f8").reshape(-1, len(labels))
        cached[sketch.drawing_id] = validate_probabilities(scores, sketch.num_strokes, len(labels))
    return cached


def needs_all_predictions(options):
    return bool(options["cache"] or options["case_filter"] or options["replay"])


def run_batches(directory, config, samples, model, policies, completed, progress):
    options = config["options"]
    labels = build_label_map(config["categories"])
    ids = list(samples)
    size = options["batch_size"]
    modes = options.get("modes", ())
    budgets = tuple(options["budgets"]) if "fixed" in modes else ()
    replay = options["replay"]
    source = nullcontext()
    if replay:
        location = (Path(replay) / "run.sqlite3").as_uri()
        source = closing(sqlite3.connect(f"{location}?mode=ro", uri=True))
    trace_all = needs_all_predictions(options)
    examples = {options["case_id"] or ids[0]} if options["plots"] else set()
    start = perf_counter()
    with closing(sqlite3.connect(directory / "run.sqlite3")) as database, source as cache:
        for offset in range(completed, len(ids), size):
            keys = ids[offset : offset + size]
            batch = [decode_sample(samples, key) for key in keys]
            predictions = read_cache(cache, batch, labels) if cache else None
            drawings = score_batch(
                model, batch, full="full" in modes, budgets=budgets, policies=policies,
                trace_ids=set(keys) if trace_all else examples, cached=predictions,
            )
            with database:
                for position, (sketch, drawing) in enumerate(zip(batch, drawings), offset):
                    decisions = {}
                    for name, (used, top5) in drawing.decisions.items():
                        key = name if modes else name.removeprefix("dynamic:")
                        decisions[key] = [used, top5.tolist()]
                    scores = list(drawing.predictions.values())
                    timeline = [[int(row.argmax()), float(row.max())] for row in scores]
                    blob = np.asarray(scores, dtype="<f8").tobytes() if options["cache"] else None
                    database.execute(
                        "INSERT INTO drawings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (position, sketch.drawing_id, labels[sketch.category], sketch.num_strokes,
                         encode(decisions), encode(timeline), blob, sha256(blob).hexdigest() if blob else None),
                    )
            done = offset + len(keys)
            speed = (done - completed) / max(perf_counter() - start, 1e-9)
            progress(done, speed)


def case_policy(options):
    """Use one decision per drawing for case selection and its timeline."""
    if "modes" in options:
        return f"dynamic:{options['policy']}"
    if options["policy"] == "fixed":
        return f"fixed({max(options['budgets'])})"
    return options["policy"]


def summarize(directory, config):
    """Rebuild exact integer counts from committed decisions, including after a restart."""
    categories = tuple(config["categories"])
    accumulators = {}
    options = config["options"]
    selected = case_policy(options)
    complete_traces = needs_all_predictions(options)
    cases = {"early_correct": [], "premature_error": [], "corrected": [] if complete_traces else None}
    with closing(sqlite3.connect(directory / "run.sqlite3")) as database:
        rows = database.execute("SELECT id,target,total,decisions,timeline FROM drawings ORDER BY position")
        for key, target, total, decisions, timeline in rows:
            for name, (used, top5) in json.loads(decisions).items():
                if name not in accumulators:
                    accumulators[name] = MetricAccumulator(categories)
                accumulators[name].record(target, np.asarray(top5), used, total)
                if name == selected and used < total:
                    if top5[0] == target:
                        cases["early_correct"].append(key)
                    else:
                        cases["premature_error"].append(key)
                        if complete_traces and any(label == target for label, _ in json.loads(timeline)[used:]):
                            cases["corrected"].append(key)
    count = config["sample_count"]
    matrices = {}
    results = {}
    for name, accumulator in accumulators.items():
        stats = accumulator.finish(count)
        matrices[name] = stats.confusion_matrix
        results[name] = {
            "sample_count": count, "top1_accuracy": stats.top1_accuracy,
            "top5_accuracy": stats.top5_accuracy, "average_strokes": stats.average_strokes,
            "stroke_saving_rate": stats.stroke_saving_rate, "per_class_accuracy": stats.per_class_accuracy,
            "unfinished_count": stats.unfinished_count, "unfinished_accuracy": stats.unfinished_accuracy,
        }
    np.savez_compressed(directory / "confusion.npz", **matrices)
    write_json(directory / "metrics.json", results)
    write_json(directory / "cases.json", cases)
    return results, cases
