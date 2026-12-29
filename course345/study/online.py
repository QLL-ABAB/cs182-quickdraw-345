"""Independent verification with the team's original sequential evaluator."""
from pathlib import Path
from hashlib import sha256
import json,gzip,sys
import numpy as np
from src.data.dataset import Sketch
from src.evaluation import PrefixClassifier,evaluate
from src.policies.baselines import confidence
from study.render import raster

root=Path('outputs')

class CNN(PrefixClassifier):
    def __init__(self,tag='gray',device='cpu'):
        import torch
        from study.train import model
        super().__init__(json.loads((root/'names.json').read_text()))
        self.device=device
        checkpoint=root/(tag+'.pt')
        expected=json.loads((root/'frozen.json').read_text())['weights'][checkpoint.name]
        if sha256(checkpoint.read_bytes()).hexdigest()!=expected:raise ValueError('unfrozen model')
        self.net=model(device)
        self.net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        self.net.eval()
        self.gray=not tag.startswith('order')
    def predict_proba_batch(self,prefixes):
        import torch
        x=torch.from_numpy(np.stack([raster(p) for p in prefixes])).to(self.device).float()/255.
        if self.gray:x=x[:,:1].expand(-1,2,-1,-1)
        with torch.inference_mode():
            return self.net(x).softmax(1).cpu().numpy()
    def predict_proba(self,prefix):return self.predict_proba_batch([prefix])[0]

def sample():
    from src.evaluation.benchmark import select_samples
    from study.prepare import archive,read_categories,verify_archive
    verify_archive(archive)
    cohort=select_samples(archive,Path('data/processed/split_ids.json'),read_categories(archive),'test',30,42,frozen=True)
    with gzip.open(root/'pilot.gz','wt') as f:
        for i,(k,(name,line)) in enumerate(cohort.items()):
            f.write(json.dumps([i,name,json.loads(line)['drawing']],separators=(',',':'))+'\n')
    print(len(cohort))

def stream():
    with gzip.open(root/'pilot.gz','rt') as f:
        for line in f:
            i,name,d=json.loads(line)
            yield Sketch(str(i),name,tuple(np.array(s,'f').T for s in d))

def run(device):
    import torch,cv2
    torch.set_num_threads(4)
    q=json.loads((root/'frozen.json').read_text())['thresholds']['gray']['3']
    def stable(s):
        return bool(s.history and s.history[-1].argmax()==s.probabilities.argmax() and s.probabilities.max()>=q['stable'])
    result=evaluate(CNN('gray',device),stream(),budgets=[1,3,5],batch_size=256,
              policies=dict(confidence=confidence(q['confidence'],inclusive=True),stable=stable))
    rows={str(k):dict(acc=v.top1_accuracy,mean=v.average_strokes,top5=v.top5_accuracy)
          for k,v in dict(result.fixed,**result.dynamic,full=result.full).items()}
    out=dict(torch=str(torch.__version__),opencv=cv2.__version__,device=device,
        cohort=sha256((root/'pilot.gz').read_bytes()).hexdigest(),scores=rows)
    print(out)
    (root/'online.json').write_text(json.dumps(out,indent=1))

if __name__=='__main__':
    if '--frozen' not in sys.argv or not (root/'frozen.json').exists(): raise RuntimeError('frozen only')
    if '--sample' in sys.argv:sample()
    else:run('cuda' if '--cuda' in sys.argv else 'cpu')

