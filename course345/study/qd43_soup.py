"""Average the two compatible end-aware checkpoints. One forward pass at deployment."""
import sys, json
import torch
import qd43_warp as w


def run(split):
    if split == "test":
        assert (w.D/"lock.json").exists()
    if torch.cuda.mem_get_info()[0] < 12*1024**3:
        raise RuntimeError("Reserve 12 GiB before starting")
    model = w.model()
    path = w.D/"soup.pt"
    if split == "val":
        states = []
        for arm in w.ARMS:
            src = w.D/(arm+".pt")
            assert w.sha(src)==json.loads((w.D/(arm+".json")).read_text())["weights"]
            states.append(torch.load(src,map_location="cpu",weights_only=True))
        state = {k:(v+states[1][k])*.5 for k,v in states[0].items()}
        torch.save(state,path)
    else:
        assert w.sha(path)==json.loads((w.D/"lock.json").read_text())["weights"][path.name]
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    count=w.predict(model,w.Data(split,True),w.D/f"soup_{split}.npz")
    print(split,count,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.055)
    assert sys.argv[1] in ("val","test")
    run(sys.argv[1])
