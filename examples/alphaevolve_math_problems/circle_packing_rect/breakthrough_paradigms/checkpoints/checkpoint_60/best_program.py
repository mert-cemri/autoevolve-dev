# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize


def circle_packing21() -> np.ndarray:
    """
    Jointly optimize 21 circle centers/radii and rectangle width W (H=2-W) to maximize sum of radii.
    Deterministic multi-start trust-constr with analytic Jacobians (+ SLSQP polish); hex-like seeded layouts.
    """
    n = 21
    s3 = np.sqrt(3.0)
    s = 2.0 + 4.0 * s3

    # Deterministic multi-start seed generator
    def make_seed(rows):
        # Build hex-like grid in unit-r space, then scale so W+H=2
        xb, yb = [], []
        for i, k in enumerate(rows):
            yb += [1.0 + i * s3] * k
            if k == 5:
                xb += [1.0 + 2.0 * j for j in range(5)]
            elif k == 4:
                xb += [2.0 + 2.0 * j for j in range(4)]
            else:
                xb += [3.0, 5.0, 7.0]
        xb = np.asarray(xb, float)
        yb = np.asarray(yb, float)
        Wfac = (xb.max() - xb.min()) + 2.0
        Hfac = 2.0 + (len(rows) - 1) * s3
        r = 2.0 / (Wfac + Hfac)
        W = Wfac * r
        x = r * xb
        y = r * yb
        return np.concatenate([x, y, np.full(n, 0.98 * r, float), [W]])

    # Seed set (all sum to 21)
    seeds = [
        [5, 4, 5, 4, 3],
        [4, 5, 4, 4, 4],
        [4, 4, 5, 4, 4],
        [4, 3, 4, 3, 4, 3],
        [5, 5, 4, 4, 3],
        [5, 4, 4, 4, 4],
        [3, 4, 5, 4, 5],
        [3, 4, 3, 4, 3, 4],
    ]
    z0 = make_seed(seeds[0])

    iu = np.triu_indices(n, 1)

    # trust-constr with analytic gradients and sparse Jacobian
    import scipy.sparse as sp

    m = iu[0].size
    nv = 3 * n + 1
    nc = 4 * n + m

    def obj(z):
        return -z[2 * n:3 * n].sum()

    def obj_grad(z):
        g = np.zeros(nv, dtype=float)
        g[2 * n:3 * n] = -1.0
        return g

    # Precompute sparsity pattern (constant)
    rows_sp = []
    cols_sp = []
    # Left walls: x_i - r_i
    for i in range(n):
        rows_sp += [i, i]
        cols_sp += [i, 2 * n + i]
    # Right walls: W - (x_i + r_i)
    for i in range(n):
        rrow = n + i
        rows_sp += [rrow, rrow, rrow]
        cols_sp += [i, 2 * n + i, 3 * n]
    # Bottom walls: y_i - r_i
    for i in range(n):
        rrow = 2 * n + i
        rows_sp += [rrow, rrow]
        cols_sp += [n + i, 2 * n + i]
    # Top walls: (2 - W) - (y_i + r_i)
    for i in range(n):
        rrow = 3 * n + i
        rows_sp += [rrow, rrow, rrow]
        cols_sp += [n + i, 2 * n + i, 3 * n]
    # Pairwise non-overlap
    base = 4 * n
    I = iu[0]
    J = iu[1]
    for k in range(m):
        i = I[k]
        j = J[k]
        row = base + k
        rows_sp += [row, row, row, row, row, row]
        cols_sp += [i, j, n + i, n + j, 2 * n + i, 2 * n + j]

    cons_sparsity = sp.csr_matrix(
        (np.ones(len(rows_sp), dtype=float), (rows_sp, cols_sp)),
        shape=(nc, nv)
    )

    def cons_fun(z):
        x, y, r, W = z[:n], z[n:2 * n], z[2 * n:3 * n], z[-1]
        H = 2.0 - W
        c = [x - r, W - (x + r), y - r, H - (y + r)]
        dx = x[I] - x[J]
        dy = y[I] - y[J]
        sr = r[I] + r[J]
        c.append(dx * dx + dy * dy - sr * sr)
        return np.concatenate(c)

    def cons_jac(z):
        x, y, r, W = z[:n], z[n:2 * n], z[2 * n:3 * n], z[-1]
        data = []
        row_idx = []
        col_idx = []

        # Left: d/dx_i = +1, d/dr_i = -1
        for i in range(n):
            row = i
            row_idx += [row, row]
            col_idx += [i, 2 * n + i]
            data += [1.0, -1.0]

        # Right: d/dW = +1, d/dx_i = -1, d/dr_i = -1
        for i in range(n):
            row = n + i
            row_idx += [row, row, row]
            col_idx += [3 * n, i, 2 * n + i]
            data += [1.0, -1.0, -1.0]

        # Bottom: d/dy_i = +1, d/dr_i = -1
        for i in range(n):
            row = 2 * n + i
            row_idx += [row, row]
            col_idx += [n + i, 2 * n + i]
            data += [1.0, -1.0]

        # Top: d/dW = -1, d/dy_i = -1, d/dr_i = -1
        for i in range(n):
            row = 3 * n + i
            row_idx += [row, row, row]
            col_idx += [3 * n, n + i, 2 * n + i]
            data += [-1.0, -1.0, -1.0]

        # Pairwise: g_ij = (xi-xj)^2 + (yi-yj)^2 - (ri+rj)^2
        dx = x[I] - x[J]
        dy = y[I] - y[J]
        sr = r[I] + r[J]
        for k in range(m):
            i = I[k]
            j = J[k]
            row = base + k
            ddx = 2.0 * dx[k]
            ddy = 2.0 * dy[k]
            dsr = -2.0 * sr[k]
            # xi, xj
            row_idx += [row, row]
            col_idx += [i, j]
            data += [ddx, -ddx]
            # yi, yj
            row_idx += [row, row]
            col_idx += [n + i, n + j]
            data += [ddy, -ddy]
            # ri, rj
            row_idx += [row, row]
            col_idx += [2 * n + i, 2 * n + j]
            data += [dsr, dsr]

        Jc = sp.csr_matrix((np.asarray(data, float), (np.asarray(row_idx, int), np.asarray(col_idx, int))), shape=(nc, nv))
        return Jc

    bnds = [(0.0, 1.9)] * (2 * n) + [(1e-8, 1.0)] * n + [(0.1, 1.9)]
    def run_trustconstr(zinit):
        try:
            r = minimize(
                obj, zinit, method='trust-constr', jac=obj_grad, bounds=bnds,
                constraints=[{'type': 'ineq', 'fun': cons_fun, 'jac': cons_jac, 'jac_sparsity': cons_sparsity}],
                options={'maxiter': 2000, 'gtol': 1e-9, 'verbose': 0, 'barrier_tol': 1e-12}
            )
            if r.success and np.all(np.isfinite(r.x)):
                return r.x
        except Exception:
            pass
        return zinit

    best_sum = -np.inf
    best_z = z0
    for rows in seeds:
        cand = run_trustconstr(make_seed(rows))
        srad = float(cand[2 * n:3 * n].sum())
        if srad > best_sum:
            best_sum, best_z = srad, cand

    # Optional SLSQP polish on the best candidate
    try:
        res2 = minimize(
            obj, best_z, method='SLSQP', jac=obj_grad, bounds=bnds,
            constraints=[{'type': 'ineq', 'fun': cons_fun, 'jac': lambda z: cons_jac(z).toarray()}],
            options={'maxiter': 600, 'ftol': 1e-12, 'disp': False}
        )
        if res2.success and np.all(np.isfinite(res2.x)) and -res2.fun >= best_sum - 1e-12:
            best_z = res2.x
    except Exception:
        pass

    z = best_z
    x, y, r, W = z[:n].copy(), z[n:2 * n].copy(), z[2 * n:3 * n].copy(), z[-1]
    H = 2.0 - W

    # Tiny feasibility clamp (trust-constr should return feasible)
    eps = 1e-12
    r = np.maximum(r, 1e-8)
    wall_lim = np.minimum.reduce([x, W - x, y, H - y])
    r = np.minimum(r, wall_lim - eps)

    # LP polish: maximize sum(r) for fixed centers using linear constraints
    try:
        from scipy.optimize import linprog
        c = -np.ones(n, dtype=float)
        A_rows = []
        b = []
        # wall constraints: r_i <= wall_lim_i - eps
        for i in range(n):
            row = np.zeros(n, dtype=float)
            row[i] = 1.0
            A_rows.append(row)
            b.append(float(wall_lim[i] - eps))
        # pairwise constraints: r_i + r_j <= d_ij - eps
        for k in range(m):
            i = I[k]; j = J[k]
            dij = float(np.hypot(x[i] - x[j], y[i] - y[j]))
            row = np.zeros(n, dtype=float)
            row[i] = 1.0; row[j] = 1.0
            A_rows.append(row)
            b.append(dij - eps)
        A_ub = np.vstack(A_rows)
        b_ub = np.asarray(b, dtype=float)
        bounds_lp = [(1e-8, None)] * n
        lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds_lp, method='highs')
        if lp.success and np.all(np.isfinite(lp.x)):
            r = lp.x
    except Exception:
        pass

    # Nonlinear polish after LP to let centers and W adapt to tightened radii
    try:
        s_before = float(r.sum())
        z_init = np.concatenate([x, y, r, [W]])
        res3 = minimize(
            obj, z_init, method='SLSQP', jac=obj_grad, bounds=bnds,
            constraints=[{'type': 'ineq', 'fun': cons_fun, 'jac': lambda z: cons_jac(z).toarray()}],
            options={'maxiter': 400, 'ftol': 1e-12, 'disp': False}
        )
        if res3.success and np.all(np.isfinite(res3.x)) and -res3.fun >= s_before - 1e-12:
            z3 = res3.x
            x, y, r, W = z3[:n].copy(), z3[n:2 * n].copy(), z3[2 * n:3 * n].copy(), float(z3[-1])
            H = 2.0 - W
            wall_lim = np.minimum.reduce([x, W - x, y, H - y])
            r = np.minimum(np.maximum(r, 1e-8), wall_lim - eps)
    except Exception:
        pass

    # One light pass to eliminate any microscopic overlaps (guard)
    for k in range(m):
        i = I[k]; j = J[k]
        d = float(np.hypot(x[i] - x[j], y[i] - y[j]))
        o = r[i] + r[j] - d
        if o > 0:
            dec = 0.5 * (o + eps)
            r[i] = max(1e-8, r[i] - dec)
            r[j] = max(1e-8, r[j] - dec)

    return np.column_stack([x, y, r])


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
