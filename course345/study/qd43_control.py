"""Continue the unchanged parent with the exact same batches, rotation and optimizer."""
import json
import sys
import torch
from torch import nn
import qd43_warp as w


class Zero(nn.Module):
    def forward(self, pooled):
        return pooled.new_zeros((len(pooled), 345))


original = w.model


def control():
    # Keep the same RNG state by constructing the experimental module first.
    # Exclude it from the computation and leave the second optimizer group empty.
    model = original()
    model.end_read = Zero()
    return model


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.055)
    if torch.cuda.mem_get_info()[0] < 12*1024**3:
        raise RuntimeError("Reserve 12 GiB before starting")
    w.model = control
    if sys.argv[1] == "fit":
        assert (w.D/"field.json").exists() and not (w.D/"control.json").exists()
        tr, va = w.Data("train", True), w.Data("val", True)
        w.train("control", tr, va)
    elif sys.argv[1] == "test":
        assert (w.D/"lock.json").exists()
        net = control()
        p = w.D/"control.pt"
        assert w.sha(p) == json.loads((w.D/"control.json").read_text())["weights"]
        net.load_state_dict(torch.load(p, weights_only=True))
        print("control", w.predict(net, w.Data("test", True), w.D/"control_test.npz"))
