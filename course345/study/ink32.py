"""Re-render just one visible stroke on the current canvas, without reading future positions."""
from pathlib import Path
import sys,json,cv2,numpy as np,torch,time,math,hashlib
from torch.nn import functional as F
from study import transfer30 as e
from study.aug29 import save,checksum
from study.fast_eval import write
from long50.study.fast_train import validate,log
class Marked(e.Data):
    def __init__(self,split,arm):
        super().__init__(split,False,128)
        self.arm=arm;self.offset=None
        if arm=='gray':return
        parts=[];sizes=[]
        for i in range(345):
            with np.load(f'fastdata/{split}/{i:03}.npz') as z:
                parts.append(z['xy']);sizes.append(z['sizes'])
                assert np.array_equal(z['ids'],self.ids[i*len(z['ids']):(i+1)*len(z['ids'])])
        xy=np.vstack(parts).astype('f')
        self.offset=np.r_[0,np.concatenate(sizes).cumsum()]
        assert self.offset[-1]==len(xy)
        self.xy=xy
        # Segmented cumulative extrema. Reset at every new drawing.
        mn=np.minimum.reduceat(xy,self.offset[:-1]);mx=np.maximum.reduceat(xy,self.offset[:-1])
        for j in range(1,int(self.n.max())):
            idx=self.first[self.n>j]+j
            mn[idx]=np.minimum(mn[idx],mn[idx-1]);mx[idx]=np.maximum(mx[idx],mx[idx-1])
        self.center=(mn+mx)/2
        self.scale=112/np.maximum((mx-mn).max(1),1.)
    def make(self,rows,t,aug=False,order=False):
        ix=self.first[rows]+t-1
        gray=self.data[ix]
        marks=np.zeros_like(gray)
        if self.arm!='gray':
            sel=np.maximum(ix-int(self.arm=='previous'),self.first[rows])
            assert (sel<=ix).all()
            left=self.offset[sel];length=self.offset[sel+1]-left
            j=left-np.r_[0,length.cumsum()[:-1]]
            pts=self.xy[np.arange(int(length.sum()))+np.repeat(j,length)]
            pts=(pts-np.repeat(self.center[ix],length,axis=0))*np.repeat(self.scale[ix],length)[:,None]
            pts=np.rint((pts+63.5)*16).astype('int32')
            base=0
            for i,l in enumerate(length):
                line=pts[base:base+l];base+=l
                if l==1:line=np.repeat(line,2,axis=0)
                cv2.polylines(marks[i,:,:,0],[line],False,255,4,cv2.LINE_AA,4)
            if not hasattr(self,'verified'):
                assert (marks.astype('int16')-gray.astype('int16')).max()<=8
                self.verified=True
        x=torch.as_tensor(np.concatenate([gray,marks],axis=3),device='cuda').permute(0,3,1,2).float()/255.
        if aug:
            a,b,c,d,h,f=torch.rand(6,len(x),device='cuda')*2-1
            theta=torch.stack([1+.11*a,.15*b+.05*c,.085*d,-.15*b,1+.11*h,.085*f],1).view(-1,2,3)
            x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False)
        return (x.contiguous(memory_format=torch.channels_last),)
class Net(e.Raster):
    def forward(self,x):
        if self.training:
            flip,w=torch.rand(2,len(x),1,1,1,device=x.device)
            x=torch.where(flip<.25,x.flip(3),x)
            x=x+((w-.6).relu()*1.5)*(F.max_pool2d(x,3,1,1)-x)
        gray=x[:,:1];mark=torch.minimum(gray,x[:,1:2])
        rgb=torch.cat([1-gray+.50*mark,1-gray,1-gray],1)
        return self.net(((rgb-self.mean)/self.sd).contiguous(memory_format=torch.channels_last))
def main(arm):
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.manual_seed(3200)
    torch.cuda.set_per_process_memory_fraction(.165)
    torch.set_float32_matmul_precision('high')
    root=Path('runs/ink32')/arm
    root.mkdir(exist_ok=True,parents=True);e.D=root
    if (root/'results.json').exists():return
    source=Path('runs/transfer30')
    sha=checksum(source/'model.pt');assert sha==json.loads((source/'frozen.json').read_text())['sha256']
    net=Net().to('cuda',memory_format=torch.channels_last)
    net.load_state_dict(torch.load(source/'model.pt',map_location='cpu',weights_only=True))
    tr=Marked('train',arm);va=Marked('val',arm)
    assert not np.intersect1d(tr.ids,va.ids).size
    cfg=dict(arm=arm,source=sha,seed=3200,batch=224,epochs=4,mark_strength=.5,lr=.00010)
    write(cfg,root/'config.json')
    opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.025,fused=True)
    ck=root/'state.pt';hist=[]
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=True)
        assert z['config']==cfg
        net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);hist=z['hist'];del z
    for epoch in range(len(hist)+1,5):
        net.train();tick=time.time();torch.manual_seed(3200+epoch)
        rng=np.random.default_rng(3200+epoch)
        rows=rng.permutation(len(tr.n));n=tr.n[rows]
        t=np.where(rng.random(len(n))<.45,n,1+(rng.random(len(n))*n).astype('int64'))
        batches=list(tr.batches(rows,t,224));seen=0;total=0.
        sig=hashlib.sha256(rows.tobytes()+t.tobytes()).hexdigest()
        for i,j in enumerate(batches):
            lr=1.e-5+4.5e-5*(1+math.cos(math.pi*(epoch-1+(i+1)/len(batches))/4))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            y=torch.as_tensor(tr.y[rows[j]],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(net(*tr.make(rows[j],t[j],True)),y,label_smoothing=.03)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
            total+=loss.detach()*len(j);seen+=len(j)
            if i in (0,49) or (i+1)%400==0:
                log(arm=arm,epoch=epoch,step=i+1,steps=len(batches),loss=float(total)/seen,seconds=round(time.time()-tick,1),peakMB=torch.cuda.max_memory_allocated()//2**20)
                assert torch.isfinite(total)
        assert seen==483000
        stat=dict(epoch=epoch,train_n=seen,seconds=time.time()-tick,loss=float(total)/seen,signature=sig,**validate(net,va,256))
        log(**stat);hist.append(stat)
        save(dict(config=cfg,net=net.state_dict(),opt=opt.state_dict(),hist=hist),ck);write(hist,root/'history.json')
    save(net.state_dict(),root/'model.pt')
    v=e.replay(net,va,'val')
    qs=[dict(rule='confidence',k=k,q=v.fit('confidence',k)) for k in [2,3,4,5,7]]
    write(dict(sha256=checksum(root/'model.pt'),thresholds=qs),root/'frozen.json')
    te=Marked('test',arm)
    assert not np.intersect1d(te.ids,va.ids).size and not np.intersect1d(te.ids,tr.ids).size
    r=e.replay(net,te,'test')
    write(dict(curves=[dict(k=k,**r.measure(r.fixed(k))) for k in [*range(1,16),'full']],
               policies=[dict(**q,**r.measure(r.stop('confidence',q['q']))) for q in qs]),root/'results.json')
    log(done=True)
if __name__=='__main__':
    assert sys.argv[1] in ('gray','latest','previous')
    main(sys.argv[1])