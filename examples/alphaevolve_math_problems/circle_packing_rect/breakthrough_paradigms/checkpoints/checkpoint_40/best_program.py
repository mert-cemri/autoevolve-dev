# EVOLVE-BLOCK-START
import numpy as np
from scipy.optimize import minimize, linprog


def circle_packing21() -> np.ndarray:
    """
    Jointly optimize 21 circle centers/radii and rectangle width W (H=2-W) to maximize sum of radii.
    Deterministic SLSQP with compact vector constraints; initialized from a feasible hex layout.
    """
    n = 21
    s3 = np.sqrt(3.0)
    s = 2.0 + 4.0 * s3
    r_eq = 2.0 / (10.0 + s)
    W0 = 10.0 * r_eq

    # Feasible hex initialization
    rows = [5, 4, 5, 4, 3]
    xs, ys = [], []
    for i, k in enumerate(rows):
        y = r_eq + i * s3 * r_eq
        if k == 5:
            xs += [r_eq + 2 * r_eq * j for j in range(5)]
        elif k == 4:
            xs += [2 * r_eq + 2 * r_eq * j for j in range(4)]
        else:
            xs += [3 * r_eq, 5 * r_eq, 7 * r_eq]
        ys += [y] * k
    x0 = np.array(xs, float)
    y0 = np.array(ys, float)
    r0 = np.full(n, 0.98 * r_eq, float)
    z0 = np.concatenate([x0, y0, r0, [W0]])

    iu = np.triu_indices(n, 1)

    def obj(z):
        return -z[2 * n:3 * n].sum()

    def obj_grad(z):
        g = np.zeros(3 * n + 1, dtype=float)
        g[2 * n:3 * n] = -1.0
        return g

    def cons_fun(z):
        x, y, r, W = z[:n], z[n:2 * n], z[2 * n:3 * n], z[-1]
        H = 2.0 - W
        c = [x - r, W - (x + r), y - r, H - (y + r)]
        dx = x[iu[0]] - x[iu[1]]
        dy = y[iu[0]] - y[iu[1]]
        sr = r[iu[0]] + r[iu[1]]
        c.append(dx * dx + dy * dy - sr * sr)
        return np.concatenate(c)

    bnds = [(0.0, 1.9)] * (2 * n) + [(1e-8, 1.0)] * n + [(0.1, 1.9)]
    res = None
    try:
        res = minimize(
            obj, z0, method='trust-constr', jac=obj_grad, bounds=bnds,
            constraints=[{'type': 'ineq', 'fun': cons_fun}],
            options={'maxiter': 2000, 'gtol': 1e-9, 'barrier_tol': 1e-12, 'verbose': 0}
        )
    except Exception:
        res = None

    z = res.x if (res is not None and res.success and np.all(np.isfinite(res.x))) else z0
    x, y, r, W = z[:n].copy(), z[n:2 * n].copy(), z[2 * n:3 * n].copy(), z[-1]
    H = 2.0 - W

    # LP polish: with fixed centers, maximize sum(r) and optimize W linearly
    did_lp = False
    try:
        m = iu[0].size
        I, J = iu
        dx = x[I] - x[J]
        dy = y[I] - y[J]
        dij = np.hypot(dx, dy)
        # Build A_ub and b_ub for constraints: ri ≤ xi, ri ≤ yi, ri - W ≤ -xi, ri + W ≤ 2 - yi, ri + rj ≤ dij
        rows = []
        b = []
        # ri ≤ xi and ri ≤ yi
        for i in range(n):
            row = np.zeros(n + 1, dtype=float)
            row[i] = 1.0
            rows.append(row.copy()); b.append(float(x[i]))
            rows.append(row.copy()); b.append(float(y[i]))
        # right: ri - W ≤ -xi
        for i in range(n):
            row = np.zeros(n + 1, dtype=float)
            row[i] = 1.0; row[-1] = -1.0
            rows.append(row); b.append(float(-x[i]))
        # top: ri + W ≤ 2 - yi
        for i in range(n):
            row = np.zeros(n + 1, dtype=float)
            row[i] = 1.0; row[-1] = 1.0
            rows.append(row); b.append(float(2.0 - y[i]))
        # pairwise: ri + rj ≤ dij
        for k in range(m):
            i = int(I[k]); j = int(J[k])
            row = np.zeros(n + 1, dtype=float)
            row[i] = 1.0; row[j] = 1.0
            rows.append(row); b.append(float(dij[k]))
        A_ub = np.vstack(rows)
        b_ub = np.array(b, dtype=float)
        # Objective: minimize -sum r
        c = np.zeros(n + 1, dtype=float)
        c[:n] = -1.0
        bounds_lp = [(1e-8, 1.0)] * n + [(0.1, 1.9)]
        lp_res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds_lp, method='highs')
        if lp_res.success and np.all(np.isfinite(lp_res.x)):
            sol = lp_res.x
            r = sol[:n].copy()
            W = float(sol[-1])
            H = 2.0 - W
            did_lp = True
    except Exception:
        did_lp = False

    # Final clamp and micro-fix
    eps = 1e-12
    r = np.maximum(r, 1e-8)
    r = np.minimum(r, np.minimum.reduce([x, W - x, y, H - y]) - eps)
    if not did_lp:
        for _ in range(2):
            moved = False
            for a in range(n):
                dxv = x[a + 1:] - x[a]
                dyv = y[a + 1:] - y[a]
                d = np.hypot(dxv, dyv)
                o = (r[a] + r[a + 1:]) - d
                if o.size:
                    viol = o > 0
                    if np.any(viol):
                        dec = 0.5 * (o[viol] + eps)
                        r[a] = max(1e-8, r[a] - dec.max())
                        r[a + 1:][viol] = np.maximum(1e-8, r[a + 1:][viol] - dec)
                        moved = True
            if not moved:
                break

    return np.column_stack([x, y, r])


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
