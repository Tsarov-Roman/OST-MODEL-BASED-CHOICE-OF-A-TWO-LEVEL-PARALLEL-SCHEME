"""Inner-level test: assembly of one block with rows split over c processes.
The T-operator rows are assembled in parallel; the U-operator, post-processing
and LU factorisation stay sequential. s = (1/S - 1/c)/(1 - 1/c)."""
import sys, time, json
sys.path.insert(0, sys.argv[1])
import numpy as np
from multiprocessing import Pool
from lsie.contour import circle
from lsie.parallel import gamma_of, nodes_for_mode
import lsie.elastic as E
from lsie.elastic import ModalElasticBIE

def make(k):
    n = nodes_for_mode(k, 1.0, 1.0); c = circle(1.0, n)
    t = np.zeros((c.n, 3), dtype=complex); t[:, 0] = np.real(c.normal); t[:, 1] = np.imag(c.normal)
    return ModalElasticBIE(c, gamma_of(k, 1.0), 1/3), t

def rows_part(args):
    k, lo0, hi0 = args
    s, _ = make(k); c = s.c; n = s.n; chunk = s._auto_chunk()
    ds = c.ds * (2.0*np.pi/n); ds_raw = c.ds; h_par = 2.0*np.pi/n
    nx_col = np.real(c.normal)[None, :]; ny_col = np.imag(c.normal)[None, :]
    z = c.z; t_par = c.t
    Ld_diag, Ds_diag = s._difference_diagonals()
    A = np.zeros((hi0-lo0, n, 3, 3), dtype=complex); row_sum0 = np.zeros((hi0-lo0, 3, 3), dtype=complex)
    for lo in range(lo0, hi0, chunk):
        hi = min(lo+chunk, hi0); rows = np.arange(lo, hi)
        dxy = z[None, :] - z[rows, None]; dx, dy = np.real(dxy), np.imag(dxy); r = np.abs(dxy)
        r[rows-lo, rows] = 1.0; dx[rows-lo, rows] = 0.0; dy[rows-lo, rows] = 0.0
        nxb = np.broadcast_to(nx_col, dx.shape); nyb = np.broadcast_to(ny_col, dx.shape)
        T0 = np.conj(np.swapaxes(np.nan_to_num(E.modal_traction(dx, dy, nxb, nyb, E._GAM_REF, s.nu, s.G)), -1, -2))
        Tg = np.conj(np.swapaxes(np.nan_to_num(E.modal_traction(dx, dy, nxb, nyb, s.gam, s.nu, s.G)), -1, -2))
        Ag = E._log_coefficients(dx, dy, r, s.gam, s.nu, s.G); dAg = E._log_coeff_grad(dx, dy, r, s.gam, s.nu, s.G)
        Lg = E._traction_from(Ag, dAg, nxb, nyb, s.gam, s.nu, s.G); del Ag, dAg
        A0c = E._log_coefficients(dx, dy, r, E._GAM_REF, s.nu, s.G); dA0c = E._log_coeff_grad(dx, dy, r, E._GAM_REF, s.nu, s.G)
        L0 = E._traction_from(A0c, dA0c, nxb, nyb, E._GAM_REF, s.nu, s.G); del A0c, dA0c
        Ldiff = np.conj(np.swapaxes(Lg - L0, -1, -2)); del Lg, L0
        dpar = t_par[None, :] - t_par[rows, None]; chord = np.abs(2.0*np.sin(dpar/2.0))
        rho = np.where(chord > 1e-14, r/np.where(chord > 1e-14, chord, 1.0), 0.0); rho[rows-lo, rows] = c.ds[rows]
        R = E._log_weights_rows(n, lo, hi)
        Dsm = (Tg - T0) - Ldiff*np.log(r)[..., None, None]
        blk0 = T0*ds[None, :, None, None]; blk0[rows-lo, rows] = 0.0
        row_sum0[rows-lo0] = blk0.sum(axis=1)
        for a in range(3):
            for b in range(3):
                aij = Ldiff[..., a, b].copy(); aij[rows-lo, rows] = Ld_diag[rows, a, b]
                sij = Dsm[..., a, b].copy(); sij[rows-lo, rows] = Ds_diag[rows, a, b]
                A[lo-lo0:hi-lo0, :, a, b] = (blk0[..., a, b] + (0.5*R*aij + h_par*(aij*np.log(rho) + sij))*ds_raw[None, :])
    return A, row_sum0

def finish(s, A, row_sum0):
    c = s.c; n = s.n; idx = np.arange(n); h_par = 2.0*np.pi/n
    S = s._cauchy_limit()
    for a in range(3):
        for b in range(3):
            d = 1.0 if a == b else 0.0
            A[idx, idx, a, b] += -0.5*d - row_sum0[:, a, b]
    M = np.zeros((3*n, 3*n), dtype=complex)
    for a in range(3):
        for b in range(3):
            M[a*n:(a+1)*n, b*n:(b+1)*n] = A[..., a, b]
    for a in range(3):
        kk = np.arange(a*n, (a+1)*n); M[kk, kk] -= 0.5
    Ds = E._diff_matrix(n); inv_ds = 1.0/c.ds
    for a in range(3):
        for b in range(3):
            M[a*n:(a+1)*n, b*n:(b+1)*n] += ((h_par*S[:, a, b]*inv_ds)[:, None]*Ds)
    return M

def run(k, cproc, pool):
    s, t = make(k); n = s.n
    t0 = time.perf_counter()
    cuts = np.linspace(0, n, cproc+1).astype(int)
    parts = pool.map(rows_part, [(k, cuts[i], cuts[i+1]) for i in range(cproc)]) if cproc > 1 else [rows_part((k, 0, n))]
    A = np.concatenate([p[0] for p in parts]); rs = np.concatenate([p[1] for p in parts])
    s.LHS = finish(s, A, rs); s.RHS_op = s._U_operator(); s._built = True
    u = s.solve(t)
    return time.perf_counter() - t0, u

if __name__ == '__main__':
    out = {}
    with Pool(2) as pool:
        for k in (16, 24):
            s_ref, t_ref = make(k); u_ref = s_ref.solve(t_ref)
            seq = []; par = []
            for r in range(4):
                ts, u1 = run(k, 1, pool); tp, u2 = run(k, 2, pool)
                seq.append(ts); par.append(tp)
            err = float(np.max(np.abs(u2 - u_ref))/np.max(np.abs(u_ref)))
            S = np.mean(seq)/np.mean(par); s_est = (1/S - 0.5)/0.5
            Sr = np.array(seq)/np.array(par); s_r = (1/Sr - 0.5)/0.5
            out[k] = {'n': s_ref.n, 'seq': seq, 'par': par, 'S': S, 's': s_est, 's_sd': float(np.std(s_r, ddof=1)), 'relerr': err}
            print(k, out[k], flush=True)
    json.dump(out, open('inner.json', 'w'), indent=1)
