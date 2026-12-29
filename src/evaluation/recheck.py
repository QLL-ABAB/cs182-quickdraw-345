"""Re-render a sample and replay each prefix directly from trained weights."""

import sys
from pathlib import Path

import numpy as np
import torch

from src.data.render import raster, sketch
from src.evaluation.clean import streams
from src.evaluation.perturb import POSITIONS, edit
from src.models.train import net


@torch.inference_mode()
def check(root):
    z = dict(np.load(root / "data.npz"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(42)
    ids = rng.choice(np.count_nonzero(z["split"] == 2), size=60, replace=False)
    attacks = {
        (e, loc): dict(np.load(root / f"attack_{e}_{loc}.npz"))
        for e in (4, 8)
        for loc in POSITIONS
    }
    for tag in ["gray42", "order42", "aug42"]:
        ch = 2 if tag.startswith("order") else 1
        model = net(ch)
        model.load_state_dict(
            torch.load(root / f"{tag}.pt", map_location="cpu", weights_only=True)
        )
        model.to(device, memory_format=torch.channels_last).eval()
        v, s = streams(root, z, tag)
        queries = []
        images = []
        for i in ids:
            d = sketch(z, s.ids[i])

            def add(d, key):
                queries.append((i, key, slice(len(images), len(images) + len(d))))
                for t in range(1, len(d) + 1):
                    images.append(raster(d[:t])[:ch])

            add(d, None)
            if ch == 1:
                for (e, loc), a in attacks.items():
                    k = rng.integers(12)
                    add(edit(d, s.ids[i], a["pos"][i], a["m"][i], e, k), (e, loc, k))
        x = torch.from_numpy(np.stack(images)).to(device).float() / 255
        probs = (
            torch.cat([model(batch).softmax(1) for batch in x.split(512)]).cpu().numpy()
        )
        for method in ["confidence", "stable"]:
            q = v.match(method, v.t[v.stop("fixed", 3)].mean())
            for i, key, sl in queries:
                p = probs[sl]
                if key is None:
                    np.testing.assert_allclose(
                        p, s.p[s.start[i] : s.end[i] + 1], atol=2e-5
                    )
                    continue
                e, loc, k = key
                previous = None
                for t, row in enumerate(p, 1):
                    label = row.argmax()
                    if row[label] >= q and (
                        method == "confidence" or label == previous
                    ):
                        break
                    previous = label
                expected = attacks[e, loc][tag + "_" + method][i, k]
                np.testing.assert_allclose(
                    [t, label, row[label], row[s.y[i]]], expected, atol=2e-5
                )
        print(
            tag,
            len(queries),
            "drawings with variants,",
            len(images),
            "freshly rendered prefixes passed",
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
