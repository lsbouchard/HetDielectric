"""Plot second-order mean / first-order SD; not an all-orders envelope."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from source_quadrature import SourceQuadrature
from source_statistics import load_runs, pair_summary


def render(theory, output):
    ws=np.logspace(-.5,2.2,36)
    fig,ax=plt.subplots(figsize=(3.6,3.5))
    styles={('OZ','phi'):('C0','-','Ornstein–Zernike, point'),
            ('OZ','U'):('C0','--','Ornstein–Zernike, charging energy'),
            ('HU','phi'):('C3','-','hyperuniform, point'),
            ('HU','U'):('C3','--','hyperuniform, charging energy')}
    for (name,ro),(color,line,label) in styles.items():
        R=[theory.mean(w,name,ro)/np.sqrt(theory.variance(w,name,ro))/theory.sigma for w in ws]
        ax.plot(ws,R,color=color,ls=line,lw=1.2,label=label)
    ax.axhline(.4,color='k',lw=.8,ls=':',label='asymptotic point-readout bound')
    for tags,name in (('OZ96+OZ96b','OZ'),('HU96','HU')):
        d=load_runs(tags)
        for ro,mk in (('phi','o'),('U','s')):
            for wa,wb in ((1.,2.),(2.,4.)):
                Xa=d[f'X{ro}_{wa}']/float(d[f'X0{ro}_{wa}'])
                Xb=d[f'X{ro}_{wb}']/float(d[f'X0{ro}_{wb}'])
                stats=pair_summary(Xa-Xb); color='C0' if name=='OZ' else 'C3'
                ax.errorbar(wa,stats['ratio']/theory.sigma,yerr=stats['ratio_SE']/theory.sigma,
                            fmt=mk,color=color,mfc='white' if ro=='U' else color,ms=4,capsize=2,lw=.8)
                mp=float(d[f'X2{ro}_{wa}'])/float(d[f'X0{ro}_{wa}'])-float(d[f'X2{ro}_{wb}'])/float(d[f'X0{ro}_{wb}'])
                vp=float(d[f'Var1{ro}_{wa}_{wb}'])
                ax.plot(wa*1.12,mp/np.sqrt(vp)/theory.sigma,'x',color=color,ms=5,mew=1.)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$w/\xi$')
    ax.set_ylabel(r'$R(w;2)/\sigma$'); ax.set_xlim(.3,160); ax.set_ylim(.02,3)
    ax.legend(fontsize=6.5,loc='upper center',bbox_to_anchor=(.45,-.2),ncol=2,
              frameon=False,columnspacing=.8,handlelength=1.6)
    fig.tight_layout(); fig.savefig(output); plt.close(fig)
    print(output)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',type=Path,required=True)
    directory=ap.parse_args().outdir
    directory.mkdir(parents=True,exist_ok=True)
    render(SourceQuadrature(),directory/'fig4_resolve.pdf')
