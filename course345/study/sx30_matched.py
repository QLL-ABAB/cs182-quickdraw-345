"""Initialization-only Tiny control, identical to the original 20-epoch mixed run."""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from study.sx30 import ROOT,transfer,write,save,StrokeTiny
from study.stroke29_train import train,evaluate
from study.sx30_pairs import verify

def main():
    work=ROOT/'matched'
    work.mkdir(parents=True,exist_ok=True)
    a=argparse.Namespace(arm='mixed',epochs=20,batch=768,lr=.0006,fraction=.15)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(a.fraction)
    torch.set_float32_matmul_precision('high')
    if not (work/'model.pt').exists():
        if not (work/'state.pt').exists():
            assert (ROOT/'tiny.pth').exists()
            torch.manual_seed(42)
            m=StrokeTiny()
            info=transfer(m,'tiny')
            torch.manual_seed(42)
            scratch=StrokeTiny()
            # Same scratch weights for all newly trained layers.
            for k in info['new_layers']:
                assert torch.equal(m.state_dict()[k],scratch.state_dict()[k])
            modified=[k for k,v in m.state_dict().items() if not torch.equal(v,scratch.state_dict()[k])]
            assert len(modified)==147 and all(k.startswith(('layers.','cls','norm.')) for k in modified)
            del scratch
            script=Path('study/stroke29_train.py')
            ref=Path('runs/stroke29/mixed/train.log')
            settings=json.loads(next(line for line in ref.read_text().splitlines() if line.startswith('{"arm":')))
            assert settings['args']==vars(a),settings['args']
            write(dict(**info,**vars(a),control='initialization_only',matched_layers=len(info['new_layers']),
                       script_sha256=hashlib.sha256(script.read_bytes()).hexdigest()),work/'init.json')
            m.cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.03,fused=True)
            save(dict(net=m.state_dict(),opt=opt.state_dict(),epoch=0,arm=a.arm,epochs=a.epochs),work/'state.pt')
            del m,opt
        train(a,work)
    if not (work/'results.json').exists():evaluate(a,work)
    result=json.loads((work/'results.json').read_text())
    result['name']='sx30_matched'
    write(result,work/'results.json')
    verify(work)

if __name__=='__main__':
    for _ in range(360):
        if (ROOT/'tiny/results.json').is_file():break
        time.sleep(10)
    if not (ROOT/'tiny/results.json').is_file():raise RuntimeError('Waiting for tiny; rerun after it exits')
    main()
