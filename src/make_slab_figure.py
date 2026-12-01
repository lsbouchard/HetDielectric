"""Supplemental, stipulated gradient-model figure; resumable per thickness."""
import argparse, fcntl, json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from slab_tm import find_modes
from quadratic_statistics import atomic
from checkpoint_utils import seal_record, read_record, verify_complete


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--outdir',type=Path,required=True)
    args=parser.parse_args(); args.outdir.mkdir(parents=True,exist_ok=True)
    with (args.outdir/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if verify_complete(args.outdir):
            print('Verified and preserving completed figure.'); return
        config={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'slab_sha256':hashlib.sha256(Path(__file__).with_name('slab_tm.py').read_bytes()).hexdigest(),
                'scope':'Conditional gradient model, not a molecular-fluid prediction'}
        cp=args.outdir/'config.json'
        if cp.exists():
            if json.loads(cp.read_text())!=config: raise RuntimeError('Changed source during resumed calculation')
        else: atomic(cp,config)
        lam=1.5e-6; k0=2*np.pi/lam; eps=2.25; kT=kL=.1/k0**2
        ds=np.linspace(.15e-6,1.1e-6,40); rows=[]
        for i,d in enumerate(ds):
            path=args.outdir/f'thickness_{i:02d}.json'
            if path.exists(): row=read_record(path)
            else:
                row={'d':float(d),'local':find_modes(k0,d,eps,0.,-1e-30,'natural',n=1500),
                     'natural':find_modes(k0,d,eps,kT,kL,'natural',n=1500),
                     'family':find_modes(k0,d,eps,kT,kL,'family',s=.5/k0,n=1500)}
                atomic(path,seal_record(row))
            rows.append(row)
        fig,ax=plt.subplots(figsize=(3.4,2.7))
        for name,mk,col,label in [('local','o','k',r'local $(\varepsilon_1^\prime,\mu=1)$'),
                                 ('natural','s','C0',r'natural $(\varepsilon_1^\prime,\mu_e)$'),
                                 ('family','^','C3',r'surface term $s=0.5/k_0$')]:
            points=[(row['d']/lam,n) for row in rows for n in row[name]]
            ax.plot(*zip(*points),marker=mk,ls='none',ms=2.5,color=col,label=label)
        ax.set_xlabel(r'$d/\lambda_0$'); ax.set_ylabel(r'$n_{\rm eff}=k_x/k_0$')
        ax.legend(fontsize=6.5,frameon=False,loc='upper left'); fig.tight_layout()
        output=args.outdir/'fig2_slab.pdf'
        if output.exists(): raise RuntimeError('Existing figure without completion marker; inspect before replacing')
        fig.savefig(output); plt.close(fig)
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.outdir.iterdir()
               if p.suffix in ('.json','.pdf')}
        atomic(args.outdir/'complete.json',{'files':files,'thicknesses':len(rows)})
        print(output)


if __name__=='__main__': main()
