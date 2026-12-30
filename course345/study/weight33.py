"""Controlled continuation. JS is a two-view adaptation of AugMix (Hendrycks et al., arXiv:1912.02781);
the time- and error-weighted variant is an experiment on this course dataset."""
from study.aug29 import Path,np,torch,F,Data,model,view,validate,log,write,save,checksum,evaluate,json,time,math,hashlib
import sys
R=Path('runs')
root=R/'weight33'
def weighted(tag,wrong_p,t,arm,gen):
    active=(t<=3)
    extra=4.*tag.float()*wrong_p
    if arm=='alltime':return 1.+extra
    assert arm=='shuffle'
    # Shuffle only among early prefixes, keep late examples unchanged.
    ids=torch.where(active)[0]
    perm=ids[torch.randperm(ids.numel(),device=t.device,generator=gen)]
    out=torch.ones_like(extra);out[ids]+=extra[perm]
    return out
source=R/'aug29/geometry'
B=256
def train(arm):
    dest=root/arm
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'results.json').is_file():return
    if (dest/'model.pt').is_file():
        evaluate(dest);return
    torch.manual_seed(313)
    start=source/'model.pt'
    assert checksum(start)==json.loads((source/'frozen.json').read_text())['sha256']
    net=model('transformer',64)
    net.load_state_dict(torch.load(start,map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.025,fused=True)
    tr=Data('train',True,64);va=Data('val',True,64)
    assert len(tr.n)==483000 and not np.intersect1d(tr.ids,va.ids).size
    config=dict(arm=arm,parent_sha256=checksum(start),epochs=4,batch=B,seed=313,penalty=2.0)
    write(config,dest/'config.json')
    ck=dest/'state.pt';hist=[]
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=True)
        assert z['config']==config
        net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);hist=z['history'];del z
    for epoch in range(len(hist)+1,5):
        net.train();tick=time.time();rng=np.random.default_rng(313+epoch)
        torch.manual_seed(313+epoch)
        rows=rng.permutation(len(tr.n));n=tr.n[rows]
        late=np.where(rng.random(len(rows))<.45,n,1+(rng.random(len(n))*n).astype('int64'))
        batches=list(tr.batches(rows,late,B,rng))
        digest=hashlib.sha256(rows.tobytes()+late.tobytes()).hexdigest()
        seen=0;losses=0.;eligible=0;trigger=0
        for i,j in enumerate(batches):
            lr=1e-5+4.5e-5*(1+math.cos(math.pi*(epoch-1+(i+1)/len(batches))/4))
            opt.param_groups[0]['lr']=lr
            x,l=tr.make(rows[j],late[j],True)
            gen=torch.Generator(device='cuda').manual_seed(3100000+epoch*100000+i)
            x,l=view(x,l,'geometry',gen)
            pos=torch.arange(x.size(1),device='cuda')[None,:]
            ends=x[...,2].bool()&(pos<l[:,None])
            t=torch.as_tensor(late[j],device='cuda')
            if i==0:assert torch.equal(ends.sum(1),t)

            # Actual sequence is truncated before model input, including all padded coordinates.
            early=l
            y=torch.as_tensor(tr.y[rows[j]],device='cuda')
            e=x.clone();e[~(pos<early[:,None])]=0
            first=ends.long().argmax(1)+1
            rand=lambda *a:torch.rand(*a,device='cuda',generator=gen)
            left=(rand(len(j))*(first-7).clamp_min(1)).long()[:,None]
            m=(pos>=left)&(pos<left+8)&(pos<first[:,None])
            scale=torch.where(rand(len(j),1)<.5,4.,8.)*(rand(len(j),1)<.5)
            
            e[...,:2]+=(m*scale)[:,:,None]*((rand(len(j),x.size(1),2)<.5).float()*2-1)
            if i==0:
                assert (early>=1).all() and (early<=l).all() and (e[~(pos<early[:,None])]==0).all()
                assert torch.equal(e[:,:,2].sum(1).long(),t-(early<l).long())
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a,b=net(torch.cat([x,e]),torch.cat([l,early])).chunk(2,0)
                loss=(F.cross_entropy(a,y,label_smoothing=.03)+F.cross_entropy(b,y,label_smoothing=.03))*.5
            # Identical prefixes in the two views. The clean control consumes the same RNG stream.
            la=a.float().log_softmax(1);lb=b.float().log_softmax(1)
            mid=torch.logaddexp(la,lb)-math.log(2)
            js=.5*((la.exp()*(la-mid)).sum(1)+(lb.exp()*(lb-mid)).sum(1))
            tag=(scale[:,0]>0)&(a.detach().argmax(-1)==y)&(b.detach().argmax(-1)!=y)
            wrong_p=b.detach().float().softmax(1).scatter(1,y[:,None],0.).amax(1)
            factor=weighted(tag,wrong_p,t,arm,gen)
            if i==0:
                ref=1.+4.*tag.float()*wrong_p*((t<=3) if arm=='shuffle' else 1.)
                assert torch.equal(factor.sort().values,ref.sort().values)
            js=js*(factor/factor.mean())
            loss=loss+config['penalty']*js.mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            losses+=loss.detach()*len(j);seen+=len(j);eligible+=tag.sum();trigger+=(tag&(wrong_p.detach()>.40)).sum()
            if i in (0,49) or (i+1)%500==0:
                log(arm=arm,epoch=epoch,step=i+1,steps=len(batches),elapsed=round(time.time()-tick,1),loss=float(losses)/seen,peak_MB=torch.cuda.max_memory_allocated()//2**20)
                assert torch.isfinite(losses)
        assert seen==483000
        assert json.loads((R/'prefix31/repeat/history.json').read_text())[epoch-1]['signature']==digest
        rec=dict(epoch=epoch,train_n=seen,views=2*seen,signature=digest,seconds=time.time()-tick,eligible=int(eligible),penalizable=int(trigger),loss=float(losses)/seen,**validate(net,va,B,30,False))
        hist.append(rec);log(**rec)
        save(dict(net=net.state_dict(),opt=opt.state_dict(),history=hist,config=config),ck)
        write(hist,dest/'history.json')
    save(net.state_dict(),dest/'model.pt')
    evaluate(dest)
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.16)
    arm=sys.argv[1]
    assert arm in ('shuffle','alltime')
    train(arm)