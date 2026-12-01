"""Continue the matched-field check at N=96 and 144, sigma=.1.

Independent atomic pair checkpoints; no old output is modified. Run under
caffeinate -i. The reference records must be from short_source_checks.py.
"""
import argparse, hashlib, json, fcntl
from pathlib import Path
import numpy as np
from short_source_checks import Problem, atomic_json
from checkpoint_utils import verify_complete, seal_record, read_record

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',type=Path,required=True)
    ap.add_argument('--reference',type=Path,required=True); a=ap.parse_args()
    a.outdir.mkdir(parents=True,exist_ok=True)
    if verify_complete(a.outdir):
        print('Preserving complete, verified refinement calculation'); return
    if not verify_complete(a.reference): raise RuntimeError('Reference refinement calculation is incomplete')
    lock=open(a.outdir/'runner.lock','a+'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg={'scripts':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['refined_source_checks.py','short_source_checks.py']},'grids':[96,144],'sigma':.1,'draws':4}
    cp=a.outdir/'config.json'
    if cp.exists():
        if json.loads(cp.read_text())!=cfg: raise RuntimeError('Configuration changed')
    else: atomic_json(cp,cfg,immutable=True)
    records=[]
    for N in (48,72):
        for j in range(4):
            rec=json.loads((a.reference/f'N{N}_draw{j}_sigma0.1.json').read_text())
            if rec['N']!=N or rec['draw']!=j or rec['sigma']!=.1 or rec['L']!=16.:
                raise RuntimeError('Reference case metadata differ')
            records.append(rec)
    for N in cfg['grids']:
        problem=None
        for j in range(4):
            path=a.outdir/f'N{N}_draw{j}_sigma0.1.json'
            if path.exists():
                rec=read_record(path)
                if rec['N']!=N or rec['draw']!=j or rec['sigma']!=.1:
                    raise RuntimeError('Fine-grid checkpoint metadata differ')
            else:
                if problem is None: problem=Problem(N)
                rec=problem.pair(j,.1); atomic_json(path,seal_record(rec),immutable=True)
            records.append(rec)
            atomic_json(a.outdir/'progress.json',{'new_pairs_complete':len(records)-8,'new_pairs_total':8})
            print(f'Completed N={N}, realization={j}',flush=True)
    result={'config':cfg,'new_solves':32,'max_true_residual':max(v['residual'] for r in records for vs in r['readouts'].values() for v in vs),'readouts':{}}
    for ro in ('phi','U'):
        values={}
        for N in (48,72,96,144):
            arr=[]
            for r in records:
                if r['N']!=N: continue
                d=np.array([x[ro]-y[ro] for x,y in zip(r['readouts']['1.0'],r['readouts']['2.0'])])
                arr.append([d.mean(),(d[0]-d[1])/2])
            values[N]=np.array(arr)
        result['readouts'][ro]={'mean_even':{str(n):float(x[:,0].mean()) for n,x in values.items()},'refinements':[]}
        for n,m in ((48,72),(72,96),(96,144)):
            x,y=values[n],values[m]
            result['readouts'][ro]['refinements'].append({'grids':[n,m],'relative_RMS_change':float(np.linalg.norm(x-y)/np.linalg.norm(y)),'relative_even_RMS_change':float(np.linalg.norm(x[:,0]-y[:,0])/np.linalg.norm(y[:,0])),'absolute_mean_even_change':float(abs(x[:,0].mean()-y[:,0].mean()))})
    atomic_json(a.outdir/'summary.json',result,immutable=True)
    atomic_json(a.outdir/'complete.json',{'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.outdir.glob('*.json') if p.name!='complete.json'}},immutable=True)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
