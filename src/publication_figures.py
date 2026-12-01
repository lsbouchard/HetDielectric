"""Plot immutable quadratures (Fig. 1) and explicitly analytical laws (Fig. 2).

Rendering is separate from calculation so cosmetic changes never invalidate
the checkpointed numerical evidence. No simulated observations are fabricated.
"""
import argparse,fcntl,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from quadratic_statistics import atomic

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--outdir',type=Path,required=True)
    ap.add_argument('--quadrature',type=Path,required=True)
    ap.add_argument('--optimum',type=Path,required=True)
    args=ap.parse_args();out=args.outdir;out.mkdir(parents=True,exist_ok=True)
    lock=open(out/'runner.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    data=args.quadrature
    numerical=[data/'config.json']+sorted(data.glob('p*_c*_w*.json'))
    assert len(numerical)==261
    coefficient=args.optimum
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    inputs={p.name:sha(p) for p in numerical+[coefficient,Path(__file__)]}
    marker=out/'complete.json'
    if marker.exists():
        info=json.loads(marker.read_text());assert info['inputs']==inputs
        assert all(sha(out/n)==h for n,h in info['files'].items());return
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(3.5,3.0),layout='constrained');records=[]
    for p in (2,4):
        for ci in (0,1):
            rows=[json.loads((data/f'p{p}_c{ci}_w{i:03d}.json').read_text()) for i in range(65)]
            records.append(dict(p=p,combination=ci,rows=rows))
            for row in rows:
                assert np.isfinite(row['R_over_sigma']) and row['variance']>0
                if 'relative_refinement' in row:assert row['relative_refinement']<2e-4
            ax.plot([r['w'] for r in rows],[r['R_over_sigma'] for r in rows],
                    color=('#176b9b' if p==2 else '#a34928'),ls=('-' if ci==0 else '--'),lw=1.3,
                    label=fr'$p={p}$, '+('two widths' if ci==0 else 'three widths'))
    ax.axhline(.4,color='.3',ls=':',lw=1,label=r'Broad-source ceiling $2/5$')
    ax.set(xscale='log',xlabel=r'Source width $w/\ell$',ylabel=r'$\mathcal{R}_\phi/\sigma$')
    ax.set_xticks([2,4,8,16,32,64],['2','4','8','16','32','64']);ax.minorticks_off()
    ax.legend(frameon=False,fontsize=6.8)
    fig.savefig(out/'fig_general_sources.pdf',dpi=200)
    plt.close(fig)
    atomic(out/'quadrature_summary.json',dict(curves=records,evaluations=260,
          refinement_checks=36,max_relative_refinement=max(r.get('relative_refinement',0) for c in records for r in c['rows'])))
    c=json.loads(coefficient.read_text())['constants']
    fig,axes=plt.subplots(2,1,figsize=(3.5,4.6),layout='constrained')
    y=np.geomspace(.1,40.,1200)
    axes[0].plot(y,c['mu']*np.sqrt(y)/np.sqrt(c['A']+c['B']*y*y),color='#176b9b',lw=1.5,label='Linear + quadratic variance')
    axes[0].plot(y,c['mu']*np.sqrt(y/c['A']),':',color='#a34928',lw=1.3,label='Linear variance')
    axes[0].axvline(c['y_star'],ls='--',color='.5',lw=.8)
    axes[0].set(xscale='log',xlabel=r'$y=\sigma w/\xi$',ylabel=r'$\mathcal{R}_{U,\leq4}/\sqrt{\sigma}$',ylim=(0,.42))
    axes[0].legend(frameon=False,fontsize=7,loc='upper left');axes[0].text(.93,.91,'(a)',transform=axes[0].transAxes)
    sigma=np.geomspace(.001,.316,1200)
    axes[1].loglog(sigma,c['R_star_prefactor']*np.sqrt(sigma),color='#176b9b',lw=1.5,label='Optimal smooth-readout law')
    axes[1].loglog(sigma,c['point_R_over_sigma']*sigma,color='#a34928',lw=1.3,label='Broad point-readout law')
    axes[1].set(xlabel=r'Dielectric contrast $\sigma$',ylabel=r'Mean / standard deviation')
    axes[1].legend(frameon=False,fontsize=7,loc='upper left');axes[1].text(.93,.04,'(b)',transform=axes[1].transAxes)
    fig.savefig(out/'fig_optimal_charging.pdf',dpi=200)
    plt.close(fig)
    atomic(marker,dict(inputs=inputs,figure_1='260 numerical quadratures; 36 refinement checks',
                      figure_2='Analytical coefficient laws evaluated on 1200-point rendering meshes; no observation markers',
                      files={p.name:sha(p) for p in out.iterdir() if p.suffix in {'.pdf','.png','.json'} and p.name!='complete.json'}))
    print(json.dumps(json.loads((out/'quadrature_summary.json').read_text())|{'curves':'four curves'},indent=2))

if __name__=='__main__':main()
