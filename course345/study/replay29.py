"""Regenerate prediction files for fusion and waiting, using only handed-over weights.
Run from course345 on Linux in a fresh copy, after fast_data and raster128.
"""
import hashlib,json,shutil
from pathlib import Path
import torch
from study.fast_eval import predict
from study.fast_train import model,POINTS

def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    for key in ['transformer','resnet18','vit']:
        source=Path('outputs/l40s_128_long')/key
        cfg=json.loads((source/'frozen.json').read_text())
        target=Path('long50/runs')/key
        target.mkdir(exist_ok=True,parents=True)
        f=source/'model.pt'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['sha256']
        args=cfg['args']
        assert args['name']==key and args['epochs']==50
        for name in ('model.pt','frozen.json','results.json'):
            if (target/name).exists():
                assert (target/name).read_bytes()==(source/name).read_bytes()
            else:shutil.copy2(source/name,target/name)
        net=model(key,args['side'])
        net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
        net.eval()
        for s in ('val','test'):
            if (target/(s+'.npz')).exists():
                raise FileExistsError('Use a fresh directory to avoid overwriting existing predictions.')
            r=predict(net,s,key in POINTS,args['order'],args['side'],target,batch=args['batch'])
            if s=='test':
                for row in json.loads((source/'results.json').read_text())['curves']:
                    acc=r.measure(r.fixed(row['k']))['correct']
                    if acc!=row['correct']:
                        print(key,row['k'],'difference in count',acc-row['correct'])
if __name__=='__main__':main()
