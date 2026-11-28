"""Verify published checksums and recompute headline results without sampling or training."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[2] / "results/revision"

def read(p):
    opener = gzip.open if p.suffix == '.gz' else open
    with opener(p, 'rt') as stream:
        return json.load(stream)

def metrics(rows, target, ceiling=False):
    def qualifies(r):
        return (r['decoded'] and all(r[k] for k in ('charge_balanced', 'electronegativity_ordered', 'packing_pass'))
                and (r['density_g_cm3'] <= target if ceiling else .9*target <= r['density_g_cm3'] <= 1.1*target))
    yield_ = mean(len({r['reduced_formula'] for r in rows[i:i+64] if qualifies(r)}) for i in range(0, len(rows), 64))
    best = mean(min(abs(r['density_g_cm3']-target) for r in rows[i:i+16] if r['decoded']) for i in range(0, len(rows), 16))
    return yield_, best

def main():
    manifest = read(HERE/'manifest.json')
    for name, digest in manifest.items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == digest, name
    totals = {'single': [], 'pair': []}
    ceilings = {'raw': [], 'single': [], 'pair': []}
    complete = read(HERE/'paired-counts/complete.json')
    for seed, record in complete.items():
        for target, expected in record['off'].items():
            t = float(target)
            path = HERE/'paired-counts'/f'replicate-s{seed}-t{t:g}-off.json.gz'
            pool = read(path)
            changes = read(path.with_name(path.name.replace('.json.gz', '-changes.json.gz')))
            assert hashlib.sha256(path.read_bytes()).hexdigest() == changes['source_sha256']
            original = pool['rows']; assert len(original) == 4096
            rows = list(original)
            for arm in ['single','pair']:
                for i,r in changes['deltas'][arm]: rows[i] = r
                result = metrics(rows,t)
                assert abs(result[0]-expected[arm]['yield'])<1e-10
                assert abs(result[1]-expected[arm]['best16'])<1e-10
                totals[arm].append(result)
            if t == 3:
                rows = list(original)
                ceilings['raw'].append(metrics(rows,t,True)[0])
                for arm in ['single','pair']:
                    for i,r in changes['deltas']['ceiling_'+arm]: rows[i]=r
                    val=metrics(rows,t,True)[0]
                    assert abs(val-expected['ceiling'][arm]['yield'])<1e-10
                    ceilings[arm].append(val)
    summary={arm:{'distinct_per_64':mean(x[0] for x in vals),'best_of_16_error':mean(x[1] for x in vals)} for arm,vals in totals.items()}
    summary['ceiling']={arm:mean(vals) for arm,vals in ceilings.items()}
    summary['external']=read(HERE/'external-generators/scores.json')['summary']
    summary['verified_files']=len(manifest)
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
