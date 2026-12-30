"""Apply the previously selected formula unchanged to 32 paths, excluding geometry/phase/mirror votes."""
from qd47_more import *
import qd47_rank as rank
def apply(split):
    out=W/"reduced_extra"
    out.mkdir(exist_ok=True)
    assert read(W/"lock.json")["selected"]=="plus"
    assert split in ("val","test")
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.06)
    assert torch.cuda.mem_get_info()[0]>12*1024**3
    lock=out/"lock.json"
    def hashes():
        return dict(base=w.sha(W/"lock.json"),script=w.sha(Path(__file__)),
                    weights={p.name:w.sha(p) for p in sorted(out.glob("*.pt"))},formula="0.5 reduced_base + 0.5 reduced_all")
    if split=="val":assert not lock.exists()
    else:assert hashes()==read(lock) and len(read(lock)["weights"])==3
    d,rows=data("reduced",split)
    features=router(d,split)
    aux=torch.cat([features[1],*prior(split,d),detail(split,d)],2)
    rank.W=out
    full=run("reduced_all",d,(features[0],aux,features[2]),split,rows)
    rank.W=W
    if split=="val":lock.write_text(json.dumps(hashes(),indent=2))
    y=d["y"][rows].numpy()
    a=np.load(W/f"score_{split}_reduced_base.npy")
    s,top=metrics(.5*(a+full),y)
    with np.load(W/f"replay_{split}.npz") as z:
        assert np.array_equal(z["ids"],d["ids"][rows])
        assert np.array_equal(a.argmax(1),z["reduced_base"][:,0])
        paired={k:compare(top[:,0],z[k][:,0],y) for k in ("old","reduced_base","plus")}
        np.savez_compressed(out/f"{split}.npz",ids=z["ids"],y=y,top=top)
    result=dict(n=len(y),metrics=s,paired=paired)
    (out/f"{split}.json").write_text(json.dumps(result,indent=2))
    print(split,s,flush=True)
if __name__=="__main__":apply(sys.argv[1])
