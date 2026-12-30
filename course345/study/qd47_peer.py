"""Expand retrieval to all permitted models. Compare equal-capacity rival evidence."""
from qd47_more import *
def rivalry(d):
    # Compare each candidate to the strongest OTHER class for that model, even if absent from the shortlist.
    keep=[i for i in range(len(A)) if i not in DROP]
    out=[]
    for off in (0,1):
        x=d["evidence"][:,:,off,keep].float()
        hi=d["conf"][:,None,off,keep]
        margin=d["margin"][:,None,off,keep]
        # A stored top-5 probability can be rounded to half precision.
        other=torch.where((x-hi).abs()<.0003,hi-margin,hi)
        gap=(torch.log1p(150*x)-torch.log1p(150*other))/5
        out.append(gap)
    return torch.cat(out,2)
def main(split):
    init(split)
    d,rows=data("union",split)
    features=router(d,split)
    extra=torch.cat([*prior(split,d),detail(split,d)],2)
    rivals=rivalry(d)
    if split=="val":
        for key in ("clean","union"):
            t,_=data(key,split)
            hit=((t["cats"]==t["y"][:,None])&t["valid"]).any(1)
            print(key,"coverage",int(hit[rows].sum()),"fit",int(hit[split_rows()[0]].sum()),flush=True)
            del t
    for name in ("union","peer_control","peer"):
        aux=[features[1],extra]
        if name!="union":aux.append(rivals*(name=="peer"))
        x=(features[0],torch.cat(aux,2),features[2])
        result=run(name,d,x,split,rows)
        save(name,result,d,rows,split)
        torch.cuda.empty_cache()
if __name__=="__main__":main(sys.argv[1])
