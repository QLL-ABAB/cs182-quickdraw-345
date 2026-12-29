"""Paired perturbations on 30 test drawings per class. Run after study.freeze.

python -m study.robust --frozen
python -m study.robust --frozen --audit  # only if full inference finished later

Only the offline evaluator sees truth. A candidate shifts a contiguous window
by independent signs on both axes. No clipping, so L-inf and affected points
are exactly matched. The search uses the random baseline as candidate zero.
"""
import argparse
from collections import deque
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.data.split import verify_archive
from src.evaluation.benchmark import (
    decode_sample, file_hash, read_json, select_samples, write_json,
)
from study.prepare import archive, meta, read_categories, root
from study.render import SIDE, raster

TAGS = ('gray', 'aug')
METHODS = ('confidence', 'stable')
TRIALS = 12
REPORT = root/'robust.json'
SPLIT = Path('data/processed/split_ids.json')
FROZEN = root/'frozen.json'
SEED = 42


def offsets(n):
    return np.r_[0, np.cumsum(n)]


def positions(p, b, drawings):
    # Offline annotation only, not an input to the classifier or policy.
    change = np.empty(len(p), np.float32)
    change[1:] = np.abs(p[1:]-p[:-1]).sum(1)
    change[b[:-1]] = np.abs(p[b[:-1]]-1/p.shape[1]).sum(1)
    critical = np.array([change[a:e].argmax() for a, e in zip(b, b[1:])])
    pos = dict(first=np.zeros_like(critical), last=np.diff(b)-1, critical=critical)
    m = np.array([min(8, len(d[0]), len(d[-1]), len(d[c])) for d,c in zip(drawings, critical)])
    return pos, m


def edit(d, i, j, m, eps, k):
    # Shared uniforms across positions, strengths, models and policies.
    rng = np.random.default_rng([2026, int(i), int(k)])
    start = int(rng.random()*(len(d[j])-m+1))
    out = list(d)
    out[j] = d[j].copy()
    out[j][start:start+m] += eps*(2*rng.integers(2, size=(m, 2))-1)
    return out


def render(job):
    # One rendering is reused by both networks and both stopping policies.
    draws, ids, pos, counts, eps = job
    size = sum(len(d)-j for d,j in zip(draws,pos)) * (TRIALS if eps else 1)
    images = np.empty((size, 1, SIDE, SIDE), np.uint8)
    a = 0
    for d, i, j, m in zip(draws, ids, pos, counts):
        for k in range(TRIALS if eps else 1):
            z = edit(d, i, j, m, eps, k) if eps else d
            for t in range(j+1, len(d)+1):
                images[a, 0] = raster(z[:t])[0]
                a += 1
    assert a == size
    return images


def stream(pool, drawings, n, pos, m, eps, workers):
    # Bound both pending and completed payloads on the 4 GiB host.
    cost = (n-pos)*(TRIALS if eps else 1)
    cuts = np.flatnonzero(np.diff(cost.cumsum()//2304))+1
    tasks = deque()
    for ids in np.split(np.arange(len(n)), cuts):
        batch = ([drawings[i] for i in ids], ids, pos[ids], m[ids], eps)
        tasks.append((ids, pool.apply_async(render, (batch,))))
        if len(tasks) >= 2*workers:
            ix, job = tasks.popleft()
            yield ix, job.get()
    while tasks:
        ix, job = tasks.popleft()
        yield ix, job.get()


def forward(images, nets):
    import torch
    from study.train import B, batch
    x = torch.from_numpy(images).cuda()
    for tag, net in nets.items():
        p = torch.cat([net(batch(u, True)) for u in x.split(B)]).softmax(1)
        yield tag, p.cpu().numpy()


def stop(pred, conf, b, method, q, previous=-1):
    """Return the first valid stop in each ragged segment, including suffixes."""
    valid = conf >= q
    if method == 'stable':
        prev = np.roll(pred, 1)
        prev[b[:-1]] = previous
        valid &= pred == prev
    valid[b[1:]-1] = True
    return np.minimum.reduceat(np.where(valid, np.arange(len(pred)), len(pred)), b[:-1])


def replay(p, b, y, method, q, previous=-1, prefix=0):
    pred, conf = p.argmax(1), p.max(1)
    at = stop(pred, conf, b, method, q, previous)
    t = at-b[:-1]+1+prefix
    return np.column_stack((t, pred[at], conf[at], p[at,y])).astype(np.float32)


def choose(a, y, base):
    wrong = a[:,:,1] != y[:,None]
    premature = wrong & (a[:,:,0] < base[:,None,0])
    return np.lexsort((a[:,:,3], ~wrong, ~premature), axis=1)[:,0]


def bootstrap(delta):
    # Multinomial sufficient counts equal resampling drawing-level differences.
    if not len(delta):
        return [None, None]
    values, counts = np.unique(delta, return_counts=True)
    samples = np.random.default_rng(SEED).multinomial(len(delta), counts/len(delta), size=5000)
    draws = (samples * values[None,:]).sum(1)/len(delta)
    return np.quantile(draws, [.025,.975]).tolist()


def mean(a):
    return float(np.mean(a, dtype=np.float64)) if len(a) else None


def summarize(a, base, y, pos):
    t, pred = a[:,:2].astype(int).T
    t0, p0 = base[:,:2].astype(int).T
    ok, correct, exposed = p0 == y, pred == y, t0 > pos
    earlier_wrong = ~correct & (t < t0)
    da, dt = correct.astype(int)-ok, t-t0
    assert not np.any(earlier_wrong & (pos+1 >= t0))
    assert np.array_equal(a[~exposed],base[~exposed])
    return dict(
        n=len(y), acc=mean(correct), avg=mean(t),
        delta_acc=mean(da), delta_avg=mean(dt),
        delta_acc_ci=bootstrap(da), delta_avg_ci=bootstrap(dt),
        clean_correct_n=int(ok.sum()), early_wrong_n=int(earlier_wrong[ok].sum()),
        early_wrong=mean(earlier_wrong[ok]), early_wrong_ci=bootstrap(earlier_wrong[ok]),
        earlier=mean(dt < 0), later=mean(dt > 0), changed=mean(dt != 0),
        exposed_n=int(exposed.sum()), exposed_acc=mean(correct[exposed]),
        exposed_delta_acc=mean(da[exposed]), exposed_delta_acc_ci=bootstrap(da[exposed]),
        exposed_correct_n=int((ok & exposed).sum()),
        exposed_early_wrong=mean(earlier_wrong[exposed & ok]),
        potentially_earlier_n=int((ok & (t0 > pos+1)).sum()),
        potentially_earlier_wrong=mean(earlier_wrong[ok & (t0 > pos+1)]),
    )


def candidates(pool, drawings, y, b, pos, m, eps, workers, nets, clean, policies, bases):
    n = np.diff(b)
    results = {k:np.empty((len(y),TRIALS,4), np.float32) for k in policies}
    # Re-evaluate every modified suffix. Reuse unchanged prefix decisions,
    # including the last visible prediction needed for the stable policy.
    clean_preds = {tag:p.argmax(1) for tag,p in clean.items()}
    for ids, images in stream(pool, drawings, n, pos, m, eps, workers):
        j = pos[ids]
        starts = np.repeat(j,TRIALS)
        truth = np.repeat(y[ids],TRIALS)
        bounds = offsets(np.repeat(n[ids]-j,TRIALS))
        assert bounds[-1] == len(images)
        for tag,p in forward(images, nets):
            pr = np.where(j == 0, -1, clean_preds[tag][b[ids]+j-1])
            for method in METHODS:
                key = tag, method
                values = replay(p, bounds, truth, method, policies[key], np.repeat(pr,TRIALS), starts)
                a = values.reshape(len(ids),TRIALS,4)
                unseen = bases[key][ids,0] <= j
                a[unseen] = bases[key][ids[unseen],None,:]
                results[key][ids] = a
    for a in results.values():
        assert np.isfinite(a).all() and (a[:,:,0] >= 1).all() and (a[:,:,0] <= n[:,None]).all()
    return results


def describe(report, data, drawings, keys, names, y, loc, pos, m, eps, policies, bases):
    common = dict(eps=eps,position=loc)
    transfer = None
    for (tag,method), q in policies.items():
        base, a = bases[tag,method], data[tag,method]
        k = choose(a,y,base)
        if transfer is None:
            transfer = k  # fixed candidate chosen against gray-confidence
        rand, best = a[:,0], a[np.arange(len(y)),k]
        assert np.all((best[:,1] != y) >= (rand[:,1] != y))
        if loc == 'last':
            assert (a[:,:,0] == base[:,None,0]).all()
        trials = dict(clean=base,random=rand,search=best)
        meta_row = dict(**common,tag=tag,method=method,threshold=q)
        for attack, values in trials.items():
            report['rows'].append(dict(**meta_row, attack=attack, **summarize(values,base,y,pos)))
        gap = (best[:,1]==y).astype(int) - (rand[:,1]==y)
        same_edit = a[np.arange(len(y)),transfer]
        report['comparisons'].append(dict(
            **meta_row,search_minus_random=mean(gap),search_minus_random_ci=bootstrap(gap),
            transfer=summarize(same_edit,base,y,pos),
            budgets=[dict(k=h,**summarize(a[np.arange(len(y)),choose(a[:,:h],y,base)],base,y,pos))
                     for h in (2,4,8)],
        ))
        if tag != 'gray' or method != 'confidence':
            continue
        changed = (base[:,1]==y) & (rand[:,1]==y) & (best[:,1]!=y)
        choices = np.flatnonzero(changed)
        if not len(choices):
            continue
        i = choices[np.argmax((base[choices,0]-best[choices,0])*2+best[choices,2])]
        d,j = drawings[i], pos[i]
        edited = edit(d,i,j,m[i],eps,k[i])[j]
        assert (np.abs(edited-d[j]) == eps).sum() == 2*m[i]
        report['cases'].append(dict(
            **meta_row,id=keys[i],label=names[y[i]],stroke=int(j+1),points=int(m[i]),
            candidate=int(k[i]+1),drawing=[v.tolist() for v in d],altered=edited.tolist(),
            **{key:dict(t=int(v[i,0]),pred=names[int(v[i,1])],conf=float(v[i,2]))
               for key,v in trials.items()},
        ))


def audit(report):
    """Compare independently recomputed pilot predictions with full-test caches."""
    if not all((root/f'test_{tag}.npz').exists() for tag in TAGS):
        return False
    all_ids,n,labels,b = meta('test')
    index = {str(k):i for i,k in enumerate(all_ids)}
    with np.load(root/'robust_clean.npz') as z:
        rows = np.array([index[k] for k in z['ids']])
        assert np.array_equal(n[rows],z['n']) and np.array_equal(labels[rows],z['y'])
        checks = []
        for tag in TAGS:
            with np.load(root/f'test_{tag}.npz') as ref:
                pred, conf = ref['top'][:,0], ref['conf']
            for method in METHODS:
                q = report['thresholds'][tag][method]
                at = stop(pred,conf,b,method,q)[rows]
                t = at-b[rows]+1
                base = z[tag+'_'+method]
                checks.append(dict(tag=tag,method=method,
                    different_t=int((t!=base[:,0]).sum()),
                    different_prediction=int((pred[at]!=base[:,1]).sum()),
                    max_stop_conf_diff=float(np.abs(conf[at]-base[:,2]).max()),
                    reference_acc=mean(pred[at]==labels[rows]),reference_avg=mean(t),
                    replay_acc=mean(base[:,1]==labels[rows]),replay_avg=mean(base[:,0])))
    report['audit'] = checks
    print('Clean replay audit:',checks,flush=True)
    return True


def run(workers, audit_only):
    from study.freeze import verify
    verify()
    if audit_only:
        report = read_json(REPORT)
        assert report['frozen_sha256'] == file_hash(FROZEN)
        if not audit(report):
            raise RuntimeError('Full test caches unavailable')
        write_json(REPORT, report)
        return
    start = perf_counter()
    frozen = read_json(FROZEN)
    q = {(tag,method):float(frozen['thresholds'][tag]['3'][method]) for tag in TAGS for method in METHODS}
    report = dict(
        archive_sha256=verify_archive(archive), split_sha256=file_hash(SPLIT), frozen_sha256=file_hash(FROZEN),
        weights_sha256={t:file_hash(root/(t+'.pt')) for t in TAGS},
        thresholds={t:{h:q[t,h] for h in METHODS} for t in TAGS},
        n=10350, per_class=30, seed=SEED, candidates=TRIALS, rows=[], comparisons=[], cases=[], audit=None,
        bootstrap='5000 paired drawing resamples, percentile 95%, seed 42',
        threat='Independent +/- eps per coordinate, no clipping. Candidate 1 is random. Search maximizes premature error then error then minimizes p(true).',
        transfer_source='gray confidence', critical='Peak L1 probability change, gray, initial uniform',
    )
    names = read_categories(archive)
    samples = select_samples(archive, SPLIT, names, 'test',30, SEED, frozen=True)
    keys = list(samples)
    sketches = [decode_sample(samples,k) for k in keys]
    drawings = [s.strokes for s in sketches]
    y = np.array([names.index(s.category) for s in sketches])
    n = np.array([len(d) for d in drawings])
    assert len(y)==10350 and np.array_equal(y,np.tile(np.arange(345),30))
    b = offsets(n)
    print('test pilot', len(y), int(b[-1]), flush=True)
    cv2.setNumThreads(1)
    with get_context('spawn').Pool(workers) as pool:
        import torch
        from study.infer import load
        from study.train import setup
        setup()
        torch.cuda.set_per_process_memory_fraction(min(.1,2.2*2**30/torch.cuda.get_device_properties(0).total_memory))
        torch.set_num_threads(1)
        with torch.inference_mode():
            nets = {t:load(t) for t in TAGS}
            clean = {t:np.empty((b[-1],345),np.float32) for t in TAGS}
            for ids,images in stream(pool,drawings,n,np.zeros_like(n),np.zeros_like(n),0,workers):
                for tag,p in forward(images,nets):
                    clean[tag][b[ids[0]]:b[ids[-1]+1]] = p
            pos,m = positions(clean['gray'],b,drawings)
            bases = {(t,h):replay(clean[t],b,y,h,v) for (t,h),v in q.items()}
            np.savez(root/'robust_clean.npz',ids=keys,n=n,y=y,m=m,**pos,
                     **{t+'_'+h:v for (t,h),v in bases.items()})
            report.update(mean_points=mean(m),critical_at_first=mean(pos['critical']==0),
                          critical_at_last=mean(pos['critical']==n-1))
            for eps in (4,8):
                for loc,j in pos.items():
                    data = candidates(pool,drawings,y,b,j,m,eps,workers,nets,clean,q,bases)
                    np.savez_compressed(root/f'robust_{loc}_{eps}.npz',**{t+'_'+h:v for (t,h),v in data.items()})
                    describe(report,data,drawings,keys,names,y,loc,j,m,eps,q,bases)
                    print(eps,loc,round(perf_counter()-start,2),'s',torch.cuda.max_memory_reserved()//2**20,'MiB',flush=True)
                    write_json(root/'robust_partial.json',report)
    assert len(report['rows'])==72
    audit(report)
    write_json(REPORT,report)
    print('DONE',REPORT,round(perf_counter()-start,2))


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--frozen',action='store_true',required=True)
    args.add_argument('--audit',action='store_true')
    args.add_argument('--workers',type=int,choices=range(1,7),default=5)
    cfg = args.parse_args()
    if not FROZEN.exists():
        args.error('Missing frozen validation thresholds')
    run(cfg.workers,cfg.audit)
