"""Frozen proxy classifiers on fresh drawings, plus test-time order controls."""

import argparse
from pathlib import Path

import numpy as np

from src.data.render import raster, sketch


def views(d, rng):
    # Keep exactly the same visible ink. Only perturb the auxiliary brightness channel.
    image = raster(d)
    ranks = rng.permutation(len(d))
    shuffled = raster([d[i] for i in ranks])[1]
    return np.stack([image[0], image[1], shuffled])


def render(z):
    rng = np.random.default_rng(182)
    inputs = np.empty((int(z["b"][-1]), 3, 48, 48), dtype=np.uint8)
    for i, a in enumerate(z["b"][:-1]):
        d = sketch(z, i)
        for t in range(len(d)):
            inputs[a + t] = views(d[: t + 1], rng)
    np.testing.assert_array_equal(inputs[z["b"][:-1], 0], inputs[z["b"][:-1], 2])
    return inputs


def run(root, out, threads):
    import torch

    from src.models.train import net

    torch.set_num_threads(threads)
    print("CPU", torch.__version__, threads, flush=True)
    z = dict(np.load(out / "data.npz"))
    assert set(z["split"]) == {2}
    x = torch.from_numpy(render(z))
    print("prefixes", len(x), flush=True)
    with torch.inference_mode():
        for seed in (42, 43, 44):
            for mode, channels in [
                ("gray", [0]),
                ("order", [0, 1]),
                ("shuffle", [0, 2]),
                ("duplicate", [0, 0]),
            ]:
                tag = f"{mode}{seed}"
                trained = f"{'gray' if mode == 'gray' else 'order'}{seed}"
                model = net(len(channels))
                model.load_state_dict(
                    torch.load(
                        root / f"{trained}.pt", weights_only=True, map_location="cpu"
                    )
                )
                model.to(memory_format=torch.channels_last).eval()

                def predict(batch):
                    a = (
                        batch[:, channels].to(
                            dtype=torch.float32, memory_format=torch.channels_last
                        )
                        / 255
                    )
                    return model(a).softmax(1)

                p = torch.cat([predict(batch) for batch in x.split(128)]).numpy()
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                if mode in ("shuffle", "duplicate"):
                    first = z["b"][:-1]
                    np.testing.assert_allclose(
                        p[first],
                        np.load(out / f"order{seed}_probs.npy")[first],
                        atol=1e-5,
                    )
                np.save(out / f"{tag}_probs.npy", p)
                print(tag, p.shape, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--threads", type=int, default=3)
    run(**vars(a.parse_args()))
