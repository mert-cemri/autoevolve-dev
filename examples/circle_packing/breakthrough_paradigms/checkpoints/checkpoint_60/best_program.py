# EVOLVE-BLOCK-START
"""
Deterministic multi-start trust-constr optimizer with analytic sparse Jacobians
for n=26 circle packing maximizing sum of radii. Falls back to SLSQP or explicit
layout if SciPy is unavailable.
"""
import numpy as np

# ---------- Utilities ----------
def _unpack(z, n):
    x = z[0:2*n:2]
    y = z[1:2*n:2]
    r = z[2*n:]
    return x, y, r

def _pack(x, y, r):
    n = len(r)
    z = np.empty(3*n, dtype=float)
    z[0:2*n:2] = x
    z[1:2*n:2] = y
    z[2*n:] = r
    return z

def _feasible(x, y, r, tol=-1e-8):
    if np.any(r < -tol) or np.any(x - r < tol) or np.any(1.0 - (x + r) < tol) or np.any(y - r < tol) or np.any(1.0 - (y + r) < tol):
        return False
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    d2 = dx*dx + dy*dy
    np.fill_diagonal(d2, np.inf)
    s = r[:, None] + r[None, :]
    return np.all(d2 - s*s >= tol)

def _initial_radii(centers, shrink=0.98):
    n = centers.shape[0]
    x, y = centers[:, 0], centers[:, 1]
    b = np.minimum.reduce([x, y, 1.0 - x, 1.0 - y])
    D = centers[:, None, :] - centers[None, :, :]
    D = np.sqrt((D*D).sum(axis=2)) + np.eye(n)*1e9
    nn = 0.5 * np.min(D, axis=1)
    r0 = np.maximum(0.0, np.minimum(b, nn)) * shrink
    return r0

# ---------- Seeds ----------
def _seed_grid_25_plus_one(eps=1e-6):
    r = 0.1 - eps
    xs = r + 2.0*r*np.arange(5, dtype=float)
    centers = [[x, y] for y in xs for x in xs]
    centers.append([4.0*r, 4.0*r])
    C = np.asarray(centers, float)
    R = np.full(26, r, float)
    R[-1] = max(r*(np.sqrt(2.0) - 1.0) - 1e-4, 1e-9)
    return C, R

def _hex_r_max(R):
    return 1.0 / (2.0 + (R - 1) * np.sqrt(3.0))

def _hex_r_horizontal_bounds(row_counts, parity):
    b = []
    for i, m in enumerate(row_counts):
        if (i % 2 == parity):
            b.append(1.0 / (2.0*m + 1.0))
        else:
            b.append(1.0 / (2.0*m))
    return min(b)

def _hex_centers(row_counts, parity, r):
    dx, dy = 2.0*r, np.sqrt(3.0)*r
    centers = []
    for i, m in enumerate(row_counts):
        y = r + i*dy
        off = r if (i % 2 == parity) else 0.0
        x0 = r + off
        for k in range(m):
            centers.append([x0 + k*dx, y])
    return np.asarray(centers, float)

def _seed_hex(row_counts, parity=0, slack=1e-6):
    R = len(row_counts)
    r = min(_hex_r_max(R), _hex_r_horizontal_bounds(row_counts, parity)) - slack
    if r <= 0:
        r = 1e-3
    C = _hex_centers(row_counts, parity, r)
    R0 = _initial_radii(C, shrink=0.95)
    return C, R0

def _jitter_centers(C, scale=1e-3):
    n = C.shape[0]
    i = np.arange(n, dtype=float) + 1.0
    dx = scale*np.sin(i*2.221)
    dy = scale*np.cos(i*1.717)
    J = C.copy()
    J[:, 0] = np.clip(J[:, 0] + dx, 0.0, 1.0)
    J[:, 1] = np.clip(J[:, 1] + dy, 0.0, 1.0)
    return J

def _seed_row_layout_4x5_plus_top6(eps=1e-6):
    r5 = 0.1 - eps
    xs5 = r5 + 2*r5*np.arange(5, dtype=float)
    ys5 = r5 + 2*r5*np.arange(4, dtype=float)
    centers = [[x, y] for y in ys5 for x in xs5]
    r6 = 1.0/12.0 - eps
    xs6 = r6 + 2*r6*np.arange(6, dtype=float)
    y6 = 1.0 - r6
    centers.extend([[x, y6] for x in xs6])
    C = np.asarray(centers, float)
    R = _initial_radii(C, shrink=0.98)
    return C, R

def _generate_seeds():
    seeds = []
    # Base seeds
    seeds.append(_seed_grid_25_plus_one(1e-6))
    seeds.append(_seed_row_layout_4x5_plus_top6(1e-6))
    # Hex-like patterns summing to 26
    hex_patterns = [
        (4,5,4,5,4,4),
        (5,4,5,4,4,4),
        (6,5,5,5,5),
        (5,6,5,5,5),
        (5,5,6,5,5),
        (5,5,5,6,5),
        (5,5,5,5,6),
    ]
    for rc in hex_patterns:
        for parity in (0, 1):
            seeds.append(_seed_hex(rc, parity, slack=1e-6))
            C, R = seeds[-1]
            seeds.append((_jitter_centers(C, 8e-4), _initial_radii(_jitter_centers(C, 8e-4), shrink=0.95)))
    # Ensure all seeds are exactly 26
    filtered = []
    for C, R in seeds:
        if C.shape[0] == 26:
            if R.shape[0] != 26:
                R = _initial_radii(C, 0.95)
            filtered.append((C, R))
    return filtered

# ---------- Optimization core (trust-constr with sparse Jacobians) ----------
def _build_constraints(n, scipy_sparse, scipy_optimize):
    from scipy.optimize import NonlinearConstraint, LinearConstraint, Bounds

    # Objective components
    def f(z): return -np.sum(z[2*n:])
    def grad(z):
        g = np.zeros_like(z)
        g[2*n:] = -1.0
        return g

    # Linear edge constraints A z within [lb, ub]
    rows = 4*n
    cols = 3*n
    data = []
    row_idx = []
    col_idx = []
    lb = np.full(rows, -np.inf, float)
    ub = np.full(rows, np.inf, float)

    # block0: x - r >= 0  => A: +1*x_i -1*r_i, lb=0
    for i in range(n):
        r = i
        row = r
        row_idx += [row, row]
        col_idx += [2*i, 2*n + i]
        data += [1.0, -1.0]
        lb[row] = 0.0

    # block1: x + r <= 1  => A: +1*x_i +1*r_i, ub=1
    for i in range(n):
        row = n + i
        row_idx += [row, row]
        col_idx += [2*i, 2*n + i]
        data += [1.0, 1.0]
        ub[row] = 1.0

    # block2: y - r >= 0  => A: +1*y_i -1*r_i, lb=0
    for i in range(n):
        row = 2*n + i
        row_idx += [row, row]
        col_idx += [2*i + 1, 2*n + i]
        data += [1.0, -1.0]
        lb[row] = 0.0

    # block3: y + r <= 1  => A: +1*y_i +1*r_i, ub=1
    for i in range(n):
        row = 3*n + i
        row_idx += [row, row]
        col_idx += [2*i + 1, 2*n + i]
        data += [1.0, 1.0]
        ub[row] = 1.0

    A = scipy_sparse.csr_matrix((np.asarray(data), (np.asarray(row_idx), np.asarray(col_idx))), shape=(rows, cols))
    lin_con = LinearConstraint(A, lb, ub)

    # Pairwise nonlinear constraints g_ij(z) >= 0 with sparse Jacobian
    iu, ju = np.triu_indices(n, k=1)
    m = len(iu)

    def g_pairs(z):
        x, y, r = _unpack(z, n)
        dx = x[iu] - x[ju]
        dy = y[iu] - y[ju]
        s = r[iu] + r[ju]
        return dx*dx + dy*dy - s*s

    def jac_pairs(z):
        x, y, r = _unpack(z, n)
        dx = x[iu] - x[ju]
        dy = y[iu] - y[ju]
        s = r[iu] + r[ju]
        rows = np.repeat(np.arange(m), 6)
        cols = np.concatenate([
            2*iu, 2*ju, 2*iu+1, 2*ju+1, 2*n+iu, 2*n+ju
        ])
        vals = np.concatenate([
            2.0*dx, -2.0*dx, 2.0*dy, -2.0*dy, -2.0*s, -2.0*s
        ])
        return scipy_sparse.csr_matrix((vals, (rows, cols)), shape=(m, 3*n))

    nlc = scipy_optimize.NonlinearConstraint(g_pairs, 0.0, np.inf, jac=jac_pairs)
    bounds = scipy_optimize.Bounds(lb=[0.0]*(2*n) + [0.0]*n, ub=[1.0]*(2*n) + [0.5]*n)
    return f, grad, bounds, lin_con, nlc

def _optimize_trust_constr(centers0, radii0, maxiter=800):
    try:
        import scipy
        from scipy import sparse as sp
        from scipy.optimize import minimize, BFGS
    except Exception:
        return None
    n = len(radii0)
    z0 = _pack(centers0[:, 0], centers0[:, 1], np.clip(radii0, 0.0, 0.5))
    f, grad, bounds, lin_con, nlc = _build_constraints(n, sp, scipy.optimize)
    res = minimize(f, z0, method='trust-constr', jac=grad, bounds=bounds,
                   constraints=[lin_con, nlc], options={'maxiter': maxiter, 'xtol': 1e-12, 'gtol': 1e-9, 'barrier_tol': 1e-12, 'verbose': 0},
                   hess=BFGS())
    if res is None or res.x is None:
        return None
    z = np.asarray(res.x, float)
    x, y, r = _unpack(z, n)
    x = np.clip(x, 0.0, 1.0); y = np.clip(y, 0.0, 1.0); r = np.clip(r, 0.0, 0.5)
    if not _feasible(x, y, r, tol=-1e-8):
        return None
    return np.stack([x, y], 1), r

# ---------- Fallback SLSQP (no sparse) ----------
def _slsqp_fallback(centers0, radii0, maxiter=1000):
    try:
        from scipy.optimize import minimize
    except Exception:
        return None
    n = len(radii0)
    z0 = _pack(centers0[:, 0], centers0[:, 1], np.clip(radii0, 0.0, 0.5))
    bnds = [(0.0, 1.0)]*(2*n) + [(0.0, 0.5)]*n

    def f(z): return -np.sum(z[2*n:])
    def g1(z):
        x, y, r = _unpack(z, n)
        return np.concatenate([x - r, 1.0 - (x + r), y - r, 1.0 - (y + r)])
    def g2(z):
        x, y, r = _unpack(z, n)
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        d2 = dx*dx + dy*dy
        s = r[:, None] + r[None, :]
        G = d2 - s*s
        iu, ju = np.triu_indices(n, 1)
        return G[iu, ju]

    cons = [{'type': 'ineq', 'fun': lambda z: g1(z)},
            {'type': 'ineq', 'fun': lambda z: g2(z)}]

    res = minimize(f, z0, method='SLSQP', bounds=bnds, constraints=cons,
                   options={'ftol': 1e-9, 'maxiter': maxiter, 'disp': False})
    if res is None or res.x is None:
        return None
    z = np.asarray(res.x, float)
    x, y, r = _unpack(z, n)
    x = np.clip(x, 0.0, 1.0); y = np.clip(y, 0.0, 1.0); r = np.clip(r, 0.0, 0.5)
    if not _feasible(x, y, r, tol=-1e-8):
        return None
    return np.stack([x, y], 1), r

# ---------- Public entry ----------
def construct_packing():
    seeds = _generate_seeds()
    best = None
    best_sum = -1.0

    # Multi-start trust-constr with analytic sparse Jacobians
    for C0, R0 in seeds:
        out = _optimize_trust_constr(C0, R0, maxiter=800)
        if out is None:
            continue
        C, R = out
        s = float(np.sum(R))
        if s > best_sum + 1e-12:
            best_sum = s
            best = (C, R)

    if best is None:
        # Fallback: try SLSQP from a few diverse seeds
        for C0, R0 in seeds[:6]:
            out = _slsqp_fallback(C0, R0, maxiter=1000)
            if out is None:
                continue
            C, R = out
            s = float(np.sum(R))
            if s > best_sum + 1e-12:
                best_sum = s
                best = (C, R)

    if best is None:
        C, R = _seed_grid_25_plus_one(1e-6)
        return C, R, float(np.sum(R))
    C, R = best
    return C, R, float(np.sum(R))
# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def run_packing():
    """Run the circle packing constructor for n=26"""
    centers, radii, sum_radii = construct_packing()
    return centers, radii, sum_radii


def visualize(centers, radii):
    """
    Visualize the circle packing

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates
        radii: np.array of shape (n) with radius of each circle
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw unit square
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    # Draw circles
    for i, (center, radius) in enumerate(zip(centers, radii)):
        circle = Circle(center, radius, alpha=0.5)
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii}")
    # AlphaEvolve improved this to 2.635

    # Uncomment to visualize:
    # visualize(centers, radii)