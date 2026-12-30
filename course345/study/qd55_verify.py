"""Recount the QD55 release without GPU, credentials, course drawings, or model files.

Run python study/qd55_verify.py from course345. The optional --export option
is for maintainers with the full internal traces. It emits no labels, IDs or coordinates.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

C = Path(__file__).resolve().parents[1]
O = C / 'outputs'
D = O / 'qd55'
E = D / 'audit.npz'
N = 103500
STAGES = {'rank': D, 'fusion_base': D/'fusion_base'}


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export():
    with np.load(O/'fixed_confidence/primary_traces.npz') as z:
        ids, y, n = [z[k] for k in ('ids', 'y', 'n')]
    assert len(np.unique(ids)) == N and np.all(np.bincount(y) == 300)
    order = np.random.default_rng().permutation(N)
    masks = {}

    def check(z):
        assert np.array_equal(z['ids'], ids) and np.array_equal(z['y'], y)

    def record(key, mask):
        masks[key] = np.packbits(mask[order])

    for stage, folder in STAGES.items():
        assert sha(folder/'trace.npz') == read(folder/'result.json')['trace']
        with np.load(folder/'trace.npz') as z:
            check(z)
            for key in read(folder/'result.json')['stats']:
                h = z[key] == y[:, None]
                assert h.shape == (N, 5)
                record(stage+'_'+key, h[:, 0])
                record(stage+'_'+key+'_top5', h.any(1))
    with np.load(D/'pairs/pred.npz') as z:
        check(z)
        for k in read(D/'pairs/paired.json')['stats']:
            record('pair_'+k, z[k] == y)
    with np.load(O/'af52_audit_1231/Base_combined_replay_test.npz') as z:
        check(z)
        record('external', z['combined_1400_4901'][:, 0] == y)
    with np.load(O/'af52/transformer/B/trace.npz') as z:
        check(z)
        assert np.array_equal(n, z['n'])
        start = n.cumsum()-n
        for m in ['direct', 'current', 'history', 'shuffled']:
            t = z[m+'_t'].astype(int)
            first = np.minimum.reduceat(
                np.where(z[m+'_p'] >= .80, np.arange(n.sum()), n.sum()), start)
            assert np.array_equal(t, np.minimum(first-start+1, n))
            record('af52_'+m, z['pred'][start+t-1] == y)
            masks['af52_'+m+'_t'] = t[order].astype('uint16')
    masks['n'] = n[order].astype('uint16')
    np.savez_compressed(E, **masks)


def verify():
    assert __debug__, 'Run without -O'
    with np.load(E, allow_pickle=False) as data:
        n = data['n']
        assert len(n) == N and n.min() > 0

        def bits(k):
            return np.unpackbits(data[k], count=N).astype(bool)

        assert np.array_equal(bits('rank_cross_mlp'), bits('fusion_base_rank_net'))
        assert np.array_equal(bits('rank_base'), bits('fusion_base_base'))
        assert np.array_equal(bits('rank_plus_reference'), bits('fusion_base_previous'))
        full = read(D/'qd48/test_report.json')['metrics']
        assert bits('rank_base').sum() == full['neither']['top1'] == 88016
        assert bits('rank_plus_reference').sum() == full['plus']['top1'] == 88283
        assert full['course']['top1'] == 87812
        plan = read(D/'qd48/lock.json')['config']
        kept = [plan['paths'][i] for i in plan['arms']['neither']['keep']]
        assert len(kept) == 33
        assert not any(s.startswith(('runs/sx30/', 'runs/stroke29/', 'runs/hybrid29')) for s in kept)
        with (D/'metrics.csv').open(encoding='utf-8-sig') as f:
            rows = {(r['stage'], r['method']): r for r in csv.DictReader(f) if r['stage'] in STAGES}
        total = 0
        for stage, folder in STAGES.items():
            r, plan = read(folder/'result.json'), read(folder/'lock.json')
            assert r['lock'] == sha(folder/'lock.json')
            assert r['selected'] == plan['selected']
            for k, stats in r['stats'].items():
                hit = bits(stage+'_'+k)
                top5 = bits(stage+'_'+k+'_top5')
                row = rows[stage, k]
                assert hit.sum() == stats.get('top1', stats.get('correct')) == int(row['correct'])
                assert top5.sum() == stats['top5']
                assert not (hit & ~top5).any()
                assert abs(hit.mean()-float(row['top1'])) < 1e-8
                assert abs(top5.mean()-float(row['top5'])) < 1e-8
                assert int(row['selected']) == int(k == r['selected'])
                total += 1
            print(stage, r['selected'], int(bits(stage+'_'+r['selected']).sum()))
        assert total == len(rows) == 30
        current = bits('fusion_base_score_mlp')
        assert current.sum() == 88519 and bits('fusion_base_score_mlp_top5').sum() == 101533
        ref = read(D/'reference/Base_combined_test.json')
        assert bits('external').sum() == ref['metrics']['combined_1400_4901']['top1'] == 91199
        paired = read(D/'external_comparison.json')
        for k, tag in [('base','rank_base'), ('previous','rank_plus_reference'), ('external','external')]:
            b = bits(tag)
            d = (current.astype(float) - b) * 100
            assert (current & ~b).sum() == paired[k]['won']
            assert (~current & b).sum() == paired[k]['lost']
            half = 1.96*d.std(ddof=1)/np.sqrt(N)
            np.testing.assert_allclose(paired[k]['ci'], [d.mean()-half, d.mean()+half])
        for k, v in read(D/'pairs/paired.json')['stats'].items():
            b = bits('pair_'+k)
            assert b.sum() == v['correct'] and (b & ~current).sum() == v['won']
            assert (~b & current).sum() == v['lost']
        for k,v in read(O/'af52/transformer/B/results.json')['metrics'].items():
            t = data['af52_'+k+'_t']
            assert np.all((t >= 1) & (t <= n))
            assert t.mean() == v['mean_strokes'] and bits('af52_'+k).mean() == v['accuracy']
        index = read(D/'latest.json')
        assert index['full_image']['source'] == 'fusion_base/result.json'
        result = read(D/index['full_image']['source'])
        assert result['selected'] == index['full_image']['selected'] == 'score_mlp'
        assert index['full_image']['top1_correct'] == int(current.sum())
        assert index['full_image']['top5_correct'] == 101533
        assert index['full_image']['n'] == N
        assert index['audit_sha256'] == sha(E)
        temporal = (O/'temporal51/stop_ensemble_final.log').read_text(encoding='utf8')
        block = temporal.split('STOPPER ENSEMBLE ON: Pure-8M')[1].split('================ STOPPER')[0]
        for label,score in [('StopEns_RNN','82.73%'),('Causal_GRU_2step','82.75%')]:
            assert any(label in ln and '(3.97): '+score in ln for ln in block.splitlines())
        print(f'PASS: {total} QD55 rows, paired tests, AF52 and temporal51. Top-1 {100*current.mean():.4f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', action='store_true', help='requires private local traces')
    if parser.parse_args().export:
        if E.exists():
            parser.error("Preserve the existing public audit file. Export to a fresh workspace.")
        export()
    verify()
