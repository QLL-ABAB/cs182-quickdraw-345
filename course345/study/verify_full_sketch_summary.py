"""Check the 71 published configurations using the tracked reports only."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs"
SUMMARY = ROOT / "qd42-47-summary"
N = 103500


def report(i, name="test_report"):
    return json.loads((ROOT / f"top1_qd{i}" / f"{name}.json").read_text(encoding="utf-8"))


def lookup(i, key, kind):
    if i == 42:
        base = report(i, "results")["metrics"]
        group = report(i, "set_results")
        if key in base:
            return base[key]
        if key == "all_avg":
            assert group["selected"] == key
            return group
        return {"top1": group["counts"][key]}
    if i == 43 and kind == "双主干":
        return report(i, "dual_results")[key]
    if i == 44:
        family, arm = key.split(".")
        group = report(i)[family]
        return group["selected"] if arm == "selected" else group["arms"][arm]
    if i == 46:
        models = report(i, "single_test" if kind == "坐标单模" else "test_report")["models"]
        return {**models[key]["full"], "k3": models[key]["k3"]["top1"]}
    if i == 47:
        if key == "rotation_test":
            return report(i, "rotation_test_counts")
        if key == "reduced_extra":
            return report(i, "reduced_test")["metrics"]
        return report(i)["metrics"][key]
    src = report(i)
    if kind == "坐标单模":
        return src["single"][key]
    return src["systems" if i == 43 else "arms"][key]


def pct(count):
    return "—" if count is None else f"{count / N:.4%}"


def main():
    md = (SUMMARY / "README.md").read_text(encoding="utf-8")
    html = (SUMMARY / "index.html").read_text(encoding="utf-8")
    md_rows = []
    for line in md.splitlines():
        if line.startswith("## [QD"):
            number = int(line[6:8])
        if line.startswith("| ") and "%" in line:
            md_rows.append((number, [cell.strip() for cell in line.strip("|").split("|")]))
    html_rows = re.findall(r"<tr data-j=.*?>(.*?)</tr>", html)
    assert len(html_rows) == len(md_rows) == 71
    seen = set()
    for (i, row), markup in zip(md_rows, html_rows):
        cells = re.findall(r"<td>(.*?)</td>", markup)
        group, kind = cells[:2]
        assert group == f"QD{i}"
        label, key = cells[2].split("<small>")
        key = key.removesuffix("</small>")
        assert (i, key, kind) not in seen
        seen.add((i, key, kind))
        assert row == [label, *cells[3:-1], "" if cells[-1] == "—" else cells[-1]], (i, key)
        stats = lookup(i, key, kind)
        correct = stats.get("top1", stats.get("correct"))
        expected = [pct(correct), f"{correct:,}", pct(stats.get("top5")), pct(stats.get("k3"))]
        assert row[1:5] == expected, (i, key, expected, row)
        uses_transfer = (i == 43 and key.startswith("transfer")) or (
            i == 44 and key.startswith("transfer.")) or (
            i == 45 and kind != "坐标单模") or (i == 47 and key != "rotation_test")
        assert row[5] == ("有" if uses_transfer else "无")
        assert row[6] == ("有" if i <= 45 else "无")
    lock = report(47, "lock")
    val = report(47, "val_report")["metrics"]
    assert max(lock["options"], key=lambda k: val[k]["top1"]) == lock["selected"] == "plus"
    assert report(47)["metrics"]["plus"]["top1"] == 88283
    assert len(lock["paths"]["clean"]) == 39 and len(lock["excluded"]) == 10
    for name in ("test_report", "val_report", "lock", "input_test", "input_val"):
        other = ROOT / "external47" / (name + ".json")
        assert report(47, name) == json.loads(other.read_text(encoding="utf-8")), name
    for k, pair in report(48, "historical_pairs").items():
        assert pair["first"] - pair["second"] == pair["gained"] - pair["lost"], k
    cfg = report(48, "plan")
    assert report(48, "lock")["config"] == cfg
    assert report(48, "mask_check") == cfg["arms"]
    for split in ("val_report", "test_report"):
        results = report(48, split)
        scores = results["metrics"]
        assert scores["plus"] == report(47, split)["metrics"]["plus"]
        for key, pair in results["paired"].items():
            a, b = key.split("_vs_")
            if b == "mean":
                b = a + "_mean"
            delta = scores[a]["top1"] - scores[b]["top1"]
            assert delta == pair["gained"] - pair["lost"]
            assert abs(delta * 100 / results["n"] - pair["delta_pp"]) < 1e-8
    print("Verified Markdown, HTML and JSON:", sorted(Counter(i for i, _, _ in seen).items()))
    print("QD47 locked primary: plus, 88283 / 103500. QD48 paired counts verified.")


if __name__ == "__main__":
    main()
