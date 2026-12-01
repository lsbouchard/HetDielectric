"""
Direct solution of the prescribed-source problem in realizations of a random dielectric.
Uses immutable antithetic-pair checkpoints, exclusive advisory lock, source/config
checks, true residual records, atomic final output, and overwrite protection.
Rerun the identical command after interruption
to resume. Legacy complete outputs are preserved and must be analyzed separately.

usage: python3 source_realizations.py N XI_OVER_H NREAL SIGMA SPECTRUM TAG  [w1,w2,w3] [seed]
   SPECTRUM = OZ   : Ornstein-Zernike, sharp cutoff Q xi = 3 pi (as in the convergence study)
            = HU2  : hyperuniform, Chat ~ (q xi)^2 exp(-(q xi)^2/2), same cutoff (beta = 2, J finite)

For each realization delta (and its antithetic partner -delta) we solve
    -div( ebar (1+delta) grad phi_w ) = rho_w - <rho_w>_box         (eps0 = 1, Q = 1, periodic, spectral CG)
for a neutralized Gaussian charge of width w centred at the origin, and record
    point readout       X_phi(w) = (2 pi)^{3/2} ebar w phi_w(0)
    self-energy readout X_U(w)   = 8 pi^{3/2} ebar w U_w,   U_w = (1/2) sum rho_w phi_w h^3.
Both equal 1/eps_loc, independent of w, for any homogeneous local dielectric in the continuum; on the periodic
lattice the homogeneous value X_0(w) is computed exactly; the analyzer divides by it before taking differences. The continuum differential observable is
    D(w;b) = X(w) - X(bw).
Also recorded: the first-order (linear-in-delta) prediction X_1 = -sum h_w delta h^3 for each realization, with
the exact lattice sensitivity kernels
    h_phi = norm ebar grad G0 . grad phi0 ,   h_U = norm (ebar/2) |grad phi0|^2 ,
so that the realization variance can be compared with (h^6/V) sum_q Chat(q) |hhat_w(q) - hhat_bw(q)|^2 and the
higher-order remainder X - X_0 - X_1 can be measured.
Predictions of the ensemble mean: second-order (Bourret) lattice kernel eps^(2)(k) = ebar[I - (1/V) sum_q Chat(q) P_L(k-q)]
(cyclic convolution, as the solver), <phi_2>hat(k) = rho_hat(k) k.M.k/(ebar k^4), M = (1/V) sum_q Chat(q) P_L(k-q).
The antithetic pair average (X(delta)+X(-delta))/2 removes odd orders exactly and is used only to estimate the mean;
the realization variance is estimated from the individual realizations.
"""
import numpy as np, sys, time
import os, json, hashlib, tempfile, fcntl
from pathlib import Path
seed = int(sys.argv[8]) if len(sys.argv) > 8 else 7
rng = np.random.default_rng(seed)

N = int(sys.argv[1]); xi = 1.0; h = xi/float(sys.argv[2]); L = N*h; V = L**3; ebar = 1.0
nreal = int(sys.argv[3]); sigma = float(sys.argv[4]); spectrum = sys.argv[5]; tag = sys.argv[6]
ws = [float(x) for x in sys.argv[7].split(',')] if len(sys.argv) > 7 else [1.0, 2.0, 4.0]
if N < 8 or N % 2 or nreal < 1 or not 0 < sigma < 1:
    raise SystemExit('Require an even N>=8, positive pair count and 0<sigma<1.')
if not ws or len(set(ws)) != len(ws) or not all(np.isfinite(w) and w>0 for w in ws):
    raise SystemExit('Source widths must be finite, positive and distinct.')
destination = Path(f'source_real_{tag}.npz')
checkpoint_dir = Path(f'source_real_{tag}.checkpoints')
if destination.exists() and not (checkpoint_dir/'config.json').exists():
    raise SystemExit(f'Preserving existing output {destination}; use periodic_sources.py to analyze it.')
checkpoint_dir.mkdir(exist_ok=True)
runner_lock = open(checkpoint_dir/'runner.lock', 'a+')
fcntl.flock(runner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
runner_lock.seek(0); runner_lock.truncate(); runner_lock.write(str(os.getpid())); runner_lock.flush()

def atomic_json(path, value, immutable=False):
    fd, tmp = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.flush(); os.fsync(stream.fileno())
        if immutable: os.link(tmp, path)
        else: os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

config = dict(N=N, h=h, nreal=nreal, sigma=sigma, spectrum=spectrum,
              ws=ws, seed=seed, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
config_path=checkpoint_dir/'config.json'
if config_path.exists():
    if json.loads(config_path.read_text()) != config:
        raise SystemExit('Checkpoint configuration/source differs; choose a new output tag.')
else:
    atomic_json(config_path, config, immutable=True)
if destination.exists():
    complete=checkpoint_dir/'complete.json'
    digest=hashlib.sha256(destination.read_bytes()).hexdigest()
    if complete.exists():
        if json.loads(complete.read_text())['sha256']!=digest:
            raise RuntimeError('Completed output checksum differs')
        raise SystemExit(f'Preserving existing output {destination}; its completion digest is valid.')
    # Recover the narrow interruption window after atomic NPZ publication but
    # before publication of its completion marker. Check every saved array.
    reconstructed={w:{key:[] for key in ('Xphi','XU','X1phi','X1U')} for w in ws}
    residuals=[]; iters=[]
    for n in range(nreal):
        saved=json.loads((checkpoint_dir/f'pair_{n:06d}.json').read_text())
        payload=saved['payload']
        raw=json.dumps(payload,sort_keys=True,allow_nan=False).encode()
        if hashlib.sha256(raw).hexdigest()!=saved['sha256'] or payload['index']!=n:
            raise RuntimeError('Checkpoint integrity failed during finalization recovery')
        for w in ws:
            for key in reconstructed[w]: reconstructed[w][key].extend(payload['values'][str(w)][key])
        residuals.extend(payload['residuals']); iters.extend(payload['iters'])
    with np.load(destination,allow_pickle=False) as data:
        if str(data['source_sha256'])!=config['source_sha256']:
            raise RuntimeError('Source digest differs in published output')
        for w in ws:
            for key,values in reconstructed[w].items():
                if not np.array_equal(data[f'{key}_{w}'],values): raise RuntimeError('Published values differ from chunks')
        if not np.array_equal(data['true_residuals'],residuals) or not np.array_equal(data['cg_iters'],iters):
            raise RuntimeError('Published solver records differ from chunks')
    atomic_json(complete,{'sha256':digest,'completed_pairs':nreal,'max_true_residual':max(residuals)},immutable=True)
    print('Recovered completion marker without modifying the complete output.',flush=True)
    raise SystemExit(0)
Qcut = np.pi/(xi/3.0)

q1 = 2*np.pi*np.fft.fftfreq(N, d=h); qr = 2*np.pi*np.fft.rfftfreq(N, d=h)
d1 = q1.copy(); d1[N//2] = 0.0; dr = qr.copy(); dr[-1] = 0.0   # derivative multipliers: Nyquist set to zero (real spectral derivative exactly skew-symmetric)
qx, qy, qz = np.meshgrid(d1, d1, dr, indexing='ij')          # half-spectrum (rfftn layout), derivative wavevectors
q2 = qx**2 + qy**2 + qz**2                                   # |D(q)|^2 (zero at Nyquist-only modes)
tqx, tqy, tqz = np.meshgrid(q1, q1, qr, indexing='ij'); tq2 = tqx**2+tqy**2+tqz**2   # true wavevectors (spectra, sources)
nyqfree = (np.abs(tqx-qx) + np.abs(tqy-qy) + np.abs(tqz-qz)) == 0                      # modes without any Nyquist index
Qx, Qy, Qz = np.meshgrid(d1, d1, d1, indexing='ij'); Q2 = Qx**2+Qy**2+Qz**2   # full spectrum derivative vectors (predictions)
TQx, TQy, TQz = np.meshgrid(q1, q1, q1, indexing='ij'); TQ2 = TQx**2+TQy**2+TQz**2

if spectrum == 'OZ':
    Cfull = 1.0/(1+TQ2*xi**2)*(np.sqrt(TQ2) <= Qcut)
elif spectrum == 'HU2':
    Cfull = (TQ2*xi**2)*np.exp(-TQ2*xi**2/2)*(np.sqrt(TQ2) <= Qcut)
else:
    raise SystemExit('unknown spectrum')
Cfull[0,0,0] = 0.0
Cfull *= sigma**2*V/Cfull.sum()          # lattice variance exactly sigma^2
Chat_half = Cfull[:, :, :N//2+1]

def make_delta():
    w = rng.normal(size=(N,N,N))
    what = np.fft.fftn(w)
    d = np.real(np.fft.ifftn(what*np.sqrt(Cfull/V)))*N**3/np.sqrt(N**3)
    d = np.clip(d, -0.8, 0.8)
    d = d - d.mean()
    if np.max(np.abs(d)) >= 1.0:
        raise RuntimeError('The generated antithetic pair is not uniformly positive; no solve was started')
    return d

def grad(p):
    ph = np.fft.rfftn(p)
    return np.array([np.fft.irfftn(1j*qx*ph, s=p.shape, axes=(0,1,2)), np.fft.irfftn(1j*qy*ph, s=p.shape, axes=(0,1,2)), np.fft.irfftn(1j*qz*ph, s=p.shape, axes=(0,1,2))])
def div(Fv):
    return np.fft.irfftn(1j*(qx*np.fft.rfftn(Fv[0]) + qy*np.fft.rfftn(Fv[1]) + qz*np.fft.rfftn(Fv[2])), s=Fv[0].shape, axes=(0,1,2))
mask = q2 > 0
def Minv(r):
    rh = np.fft.rfftn(r); out = np.zeros_like(rh); out[mask] = rh[mask]/(ebar*q2[mask])
    return np.fft.irfftn(out, s=r.shape, axes=(0,1,2))
def solve(eps, f):
    """-div(eps grad phi) = f (zero-mean f), periodic, preconditioned CG; returns phi (zero mean), iteration count."""
    A = lambda p: -div(eps*grad(p))
    x = np.zeros_like(f); r = f.copy(); z = Minv(r); p = z.copy()
    rz = np.vdot(r, z); b0 = np.linalg.norm(f); nit = 0
    for it in range(300):
        Ap = A(p); alpha = rz/np.vdot(p, Ap)
        x += alpha*p; r -= alpha*Ap; nit = it+1
        if np.linalg.norm(r) < 1e-10*b0: break
        z = Minv(r); rz_new = np.vdot(r, z); p = z + (rz_new/rz)*p; rz = rz_new
    true_residual=float(np.linalg.norm(f-A(x))/b0)
    if not np.isfinite(true_residual) or true_residual > 1e-9:
        raise RuntimeError(f'True residual failed: {true_residual}')
    return x - x.mean(), nit, true_residual

# geometry: minimum-image radius
x1 = (np.arange(N)*h + L/2) % L - L/2
X, Y, Z = np.meshgrid(x1, x1, x1, indexing='ij'); R2 = X**2+Y**2+Z**2
i0 = (0, 0, 0)

# homogeneous Green function G0 (density-normalised): -ebar Lap G0 = delta_lattice/h^3
G0hat = np.zeros_like(q2); G0hat[mask] = 1.0/(ebar*q2[mask])
G0 = np.fft.irfftn(G0hat, s=(N,N,N), axes=(0,1,2))/h**3
gG0 = grad(G0)

sources = {}
for w in ws:
    rhohat_h = np.exp(-tq2*w**2/2)*mask*nyqfree   # periodic image sum of the unit Gaussian, neutralised (q=0 removed), Nyquist-free
    rho = np.fft.irfftn(rhohat_h, s=(N,N,N), axes=(0,1,2))/h**3
    phi0 = Minv(rho)                                                      # homogeneous solution
    gphi0 = grad(phi0)
    nphi = (2*np.pi)**1.5*ebar*w; nU = 8*np.pi**1.5*ebar*w
    X0phi = nphi*phi0[i0]; X0U = nU*0.5*np.sum(rho*phi0)*h**3
    hphi = nphi*ebar*np.sum(gG0*gphi0, axis=0)                           # X_1 = -sum h delta h^3
    hU = nU*0.5*ebar*np.sum(gphi0**2, axis=0)
    # second-order mean via Bourret lattice kernel: M_ij(k) = (1/V) sum_q Chat(q) P_L,ij(k-q)  (cyclic convolution)
    PL = {}
    Q2m = np.where(Q2 > 0, Q2, 1.0)
    comps = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
    Qv = [Qx, Qy, Qz]
    FC = np.fft.fftn(Cfull)
    Mk = {}
    for (i,j) in comps:
        P = Qv[i]*Qv[j]/Q2m; P[0,0,0] = 0.0
        Mk[(i,j)] = np.real(np.fft.ifftn(FC*np.fft.fftn(P)))/V
    kMk = (Qx**2*Mk[(0,0)] + Qy**2*Mk[(1,1)] + Qz**2*Mk[(2,2)] + 2*Qx*Qy*Mk[(0,1)] + 2*Qx*Qz*Mk[(0,2)] + 2*Qy*Qz*Mk[(1,2)])
    rhohat = np.fft.fftn(rho)
    phi2hat = np.zeros_like(rhohat); nz = Q2 > 0
    phi2hat[nz] = rhohat[nz]*kMk[nz]/(ebar*Q2[nz]**2)
    phi2 = np.real(np.fft.ifftn(phi2hat))
    X2phi = nphi*phi2[i0]; X2U = nU*0.5*np.sum(rho*phi2)*h**3      # note: <U_2> = (1/2) sum rho phi_2 (phi_2 = ensemble-mean second-order potential)
    # first-order variances: (h^6/V) sum_q Chat |hhat|^2
    hphi_hat = np.fft.fftn(hphi); hU_hat = np.fft.fftn(hU)
    sources[w] = dict(rho=rho, X0phi=X0phi, X0U=X0U, hphi=hphi, hU=hU, X2phi=X2phi, X2U=X2U, hphi_hat=hphi_hat, hU_hat=hU_hat, nphi=nphi, nU=nU)
    print(f"w/xi={w}: X0_phi={X0phi:.6f} X0_U={X0U:.6f} (continuum 1); 2nd-order mean shift: phi {X2phi:.6e}, U {X2U:.6e}; "
          f"Var1 phi {np.sum(Cfull*np.abs(hphi_hat)**2)*h**6/V:.4e}, U {np.sum(Cfull*np.abs(hU_hat)**2)*h**6/V:.4e}", flush=True)

def var1(hh1, hh2):
    return np.sum(Cfull*np.abs(hh1-hh2)**2)*h**6/V

res = {w: dict(Xphi=[], XU=[], X1phi=[], X1U=[]) for w in ws}
iters = []
residuals = []
t0 = time.time()
for n in range(nreal):
    d = make_delta()
    chunk = checkpoint_dir/f'pair_{n:06d}.json'
    if chunk.exists():
        saved=json.loads(chunk.read_text())
        raw=json.dumps(saved['payload'],sort_keys=True,allow_nan=False).encode()
        if hashlib.sha256(raw).hexdigest()!=saved['sha256']:
            raise RuntimeError(f'Checkpoint checksum failed: {chunk}')
        saved=saved['payload']
        if saved['index']!=n: raise RuntimeError('Checkpoint index mismatch')
        for w in ws:
            for key in res[w]: res[w][key].extend(saved['values'][str(w)][key])
        iters.extend(saved['iters']); residuals.extend(saved['residuals'])
        continue
    pair_values={w:{key:[] for key in res[w]} for w in ws}
    pair_iters=[]; pair_residuals=[]
    for sgn in (+1, -1):
        eps = ebar*(1+sgn*d)
        for w in ws:
            S = sources[w]
            phi, nit, true_residual = solve(eps, S['rho']); iters.append(nit)
            residuals.append(true_residual); pair_iters.append(nit); pair_residuals.append(true_residual)
            res[w]['Xphi'].append(S['nphi']*phi[i0]); res[w]['XU'].append(S['nU']*0.5*np.sum(S['rho']*phi)*h**3)
            res[w]['X1phi'].append(-np.sum(S['hphi']*sgn*d)*h**3); res[w]['X1U'].append(-np.sum(S['hU']*sgn*d)*h**3)
            for key in res[w]: pair_values[w][key].append(float(res[w][key][-1]))
    payload={'index':n,'values':{str(w):v for w,v in pair_values.items()},'iters':pair_iters,'residuals':pair_residuals}
    raw=json.dumps(payload,sort_keys=True,allow_nan=False).encode()
    atomic_json(chunk,{'payload':payload,'sha256':hashlib.sha256(raw).hexdigest()},immutable=True)
    atomic_json(checkpoint_dir/'progress.json',{'completed_pairs':n+1,'total_pairs':nreal})
    if n % 5 == 0:
        print(f"realization {n} ({time.time()-t0:.0f} s), last CG iterations {nit}", flush=True)

out = dict(N=N, h=h, xi=xi, L=L, sigma=sigma, spectrum=spectrum, Qcut=Qcut, ws=np.array(ws), nreal=nreal, cg_iters=np.array(iters),
           cg_nfail=int(np.sum(np.array(iters) >= 300)), seed=seed)
out['true_residuals']=np.array(residuals)
out['source_sha256']=config['source_sha256']
for w in ws:
    for key in ('Xphi','XU','X1phi','X1U'):
        out[f'{key}_{w}'] = np.array(res[w][key])
    for key in ('X0phi','X0U','X2phi','X2U'):
        out[f'{key}_{w}'] = sources[w][key]
for i, wa in enumerate(ws):
    for wb in ws[i+1:]:
        out[f'Var1phi_{wa}_{wb}'] = var1(sources[wa]['hphi_hat']/sources[wa]['X0phi'], sources[wb]['hphi_hat']/sources[wb]['X0phi'])
        out[f'Var1U_{wa}_{wb}'] = var1(sources[wa]['hU_hat']/sources[wa]['X0U'], sources[wb]['hU_hat']/sources[wb]['X0U'])
for w in ws:
    out[f'Var1phi_{w}'] = var1(sources[w]['hphi_hat']/sources[w]['X0phi'], 0.0)
    out[f'Var1U_{w}'] = var1(sources[w]['hU_hat']/sources[w]['X0U'], 0.0)
fd, temporary=tempfile.mkstemp(prefix=destination.name+'.',dir=destination.parent)
try:
    with os.fdopen(fd,'wb') as stream:
        np.savez(stream,**out); stream.flush(); os.fsync(stream.fileno())
    os.link(temporary,destination)  # Atomic publication, refuses overwrite.
finally:
    if os.path.exists(temporary): os.unlink(temporary)
atomic_json(checkpoint_dir/'complete.json',{'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
             'completed_pairs':nreal,'max_true_residual':max(residuals)},immutable=True)
print(f"done: {len(iters)} solves, max CG iterations {max(iters)}, non-converged {out['cg_nfail']}, {time.time()-t0:.0f} s")
