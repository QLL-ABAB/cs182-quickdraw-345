"""Public proxy only. Sample complete records from disjoint raw byte windows."""

import hashlib
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("data/external")
WORDS = "clock apple banana bicycle car cat dog fish sun flower tree house umbrella airplane guitar".split()


def fetch(word):
    url = f"https://storage.googleapis.com/quickdraw_dataset/full/raw/{word}.ndjson"
    dst = ROOT / (word + ".ndjson")
    if dst.exists():
        return
    rng = random.Random("cs182raw42" + word)
    rows = {}
    for start in [
        1_000_000,
        31_000_000,
        61_000_000,
        91_000_000,
        121_000_000,
        151_000_000,
    ]:
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--max-time",
                "100",
                "--range",
                f"{start}-{start + 1999999}",
                url,
            ]
        )
        assert len(data) == 2000000
        for line in data.splitlines()[1:-1]:
            x = json.loads(line)
            assert x["word"] == word
            if x["drawing"] and all(
                s[0] and len(s[0]) == len(s[1]) for s in x["drawing"]
            ):
                rows[x["key_id"]] = line
        if len(rows) >= 2500 and start >= 61000000:
            break
    out = b"\n".join(rng.sample(list(rows.values()), 2000)) + b"\n"
    dst.with_suffix(".part").write_bytes(out)
    dst.with_suffix(".part").replace(dst)
    print(word, start, len(rows), hashlib.sha256(out).hexdigest(), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, WORDS))
