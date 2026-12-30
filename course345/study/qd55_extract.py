"""Read-only expert extraction, Quick Draw course images only, using general ImageNet trunks."""
import sys, time, os, json, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
W=Path(__file__).resolve().parent
P=Path("runs/paper_bench")
sys.path.insert(0,str(P.resolve()))
from run_bench import MODEL_SPECS,FullSketchData,forward_batch,build_model,render_image_batch
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
@torch.inference_mode()
def run(split,names):
    if split=='test':assert (W/'lock.json').exists()
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.09)
    ds=FullSketchData(split,'cuda')
    rows=np.arange(len(ds.ids))
    if split=='val':rows=(np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None])[:,200:].ravel()
    with np.load('runs/top1_qd48/replay_'+split+'.npz') as z:
        print('replay',z.files,z['ids'].shape,z['neither'].shape,flush=True)
        assert np.array_equal(ds.ids[rows],z['ids']) and np.array_equal(ds.y[rows],z['y'])
    for name in names:
        variant=name.endswith('_zoom')
        base=name.removesuffix('_zoom')
        assert base in ['ours_coord','ours_convnext','ours_r50','vanilla_r50']
        output=W/(split+'_'+name+'.npz')
        if output.exists():continue
        folder=P/'results'/base/'n1400'
        spec=MODEL_SPECS[base]
        model=build_model(base)
        path=folder/'best.pt'
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        model.cuda().eval()
        start=time.time();scores=np.zeros((len(ds.n),345),'f')
        for j,br in enumerate(ds.length_batches(rows,max(spec['batch'],256))):
            if variant:
                x,l,y=ds.make_point_batch(br,aug_mode='none',rng_gpu=None)
                img=render_image_batch(x,l,mode=spec['render'],side=128,training=False,rng_gpu=None)
                img=F.interpolate(img,size=(160,160),mode='bilinear',align_corners=False)
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(img)
            else:logits,y=forward_batch(model,spec,ds,br,False,None)
            scores[br]=logits.float().cpu().numpy()
            if j%40==0:
                while torch.cuda.mem_get_info()[0]<12*1024**3:time.sleep(20)
                time.sleep(.08)
        q=scores[rows];assert np.isfinite(q).all() and np.all(q.std(1)>0)
        tmp=output.with_suffix('.temp.npz')
        np.savez(tmp,ids=ds.ids[rows],y=ds.y[rows],s=q,model=sha(path))
        tmp.replace(output)
        print(split,name,len(rows),float(time.time()-start),'seconds',flush=True)
        del model
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
