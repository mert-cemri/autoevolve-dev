# EVOLVE-BLOCK-START
"""Deterministic constructor for n=26 using asymmetric hex-layer templates + analytic radii (SLSQP optional)."""
import numpy as np

def construct_packing():
    """
    Build a diverse family of explicit hex-like templates that total 26 centers,
    compute feasible radii analytically, optionally refine by SLSQP with exact
    constraints, and return the best by sum of radii.
    """
    templates = []
    # Asymmetric 5-row patterns (all sum to 26), crafted to reduce edge losses
    templates += [
        _rows([6, 5, 4, 5, 6], ys=[0.14, 0.34, 0.50, 0.66, 0.86]),
        _rows([6, 5, 4, 5, 6], ys=[0.12, 0.30, 0.50, 0.70, 0.88]),
        _rows([5, 5, 6, 5, 5], ys=[0.10, 0.28, 0.50, 0.72, 0.90]),
        _rows([6, 6, 4, 5, 5], ys=[0.13, 0.31, 0.50, 0.69, 0.87]),
        _rows([4, 5, 6, 5, 6], ys=[0.12, 0.30, 0.50, 0.70, 0.88]),
    ]
    # Six-row softer profile to ease border pressure
    templates += [
        _rows([3, 5, 5, 5, 5, 3], ys=np.linspace(0.12, 0.88, 6).tolist()),
        _rows([4, 4, 5, 4, 5, 4], ys=[0.14, 0.27, 0.42, 0.58, 0.73, 0.86]),
    ]

    # Analytic radii evaluation
    best_s, best_C, best_r = -1.0, None, None
    for C in templates:
        r = _greedy_radii(C)
        s = float(np.sum(r))
        if s > best_s:
            best_s, best_C, best_r = s, C, r

    # Optional SLSQP joint refinement (keeps deterministic outcome)
    C1, r1 = _opt_slsqp(best_C, best_r)
    C2, r2 = _final_repair(C1, r1)
    return C2, r2, float(np.sum(r2))


# --------------------- Template builders ---------------------

def _xs(m, variant=0):
    if m == 6:
        base = np.array([1/12, 1/4, 5/12, 7/12, 3/4, 11/12], dtype=float)
        if variant == 1: base += 0.005 * np.array([1,-1,1,-1,1,-1])
        return np.clip(base, 0.02, 0.98)
    if m == 5:
        base = np.array([0.10, 0.30, 0.50, 0.70, 0.90], dtype=float)
        if variant == 1: base += 0.01 * np.array([-1,1,-1,1,-1])
        return np.clip(base, 0.02, 0.98)
    if m == 4: return np.array([0.20, 0.40, 0.60, 0.80], dtype=float)
    if m == 3: return np.array([0.25, 0.50, 0.75], dtype=float)
    if m == 2: return np.array([1/3, 2/3], dtype=float)
    # even spread fallback
    return np.linspace(1.0/(m+1), m/(m+1), m)

def _rows(counts, ys, variant=0):
    centers = []
    for y, m in zip(ys, counts):
        for x in _xs(int(m), variant=variant):
            centers.append([x, y])
    return np.array(centers, dtype=float)


# --------------------- Analytic feasible radii ---------------------

def _border_bounds(C):
    x, y = C[:, 0], C[:, 1]
    return np.minimum.reduce([x, y, 1.0 - x, 1.0 - y])

def _greedy_radii(C, passes=10, eps=1e-12):
    n = C.shape[0]
    r = _border_bounds(C).astype(float)
    # Precompute pairs sorted by distance (tightest first)
    dxy = C[:, None, :] - C[None, :, :]
    D = np.sqrt((dxy[..., 0] ** 2) + (dxy[..., 1] ** 2) + 1e-30)
    pairs = [(D[i, j], i, j) for i in range(n - 1) for j in range(i + 1, n)]
    pairs.sort(key=lambda t: t[0])

    for _ in range(passes):
        changed = False
        for d, i, j in pairs:
            s = r[i] + r[j]
            allow = max(0.0, d - eps)
            if s > allow:
                over = s - allow
                if r[i] >= r[j]:
                    nr = max(0.0, r[i] - over)
                    if nr < r[i]:
                        r[i] = nr; changed = True
                else:
                    nr = max(0.0, r[j] - over)
                    if nr < r[j]:
                        r[j] = nr; changed = True
        # Re-clip to borders
        rb = _border_bounds(C)
        nr = np.minimum(r, np.maximum(0.0, rb - eps))
        if np.any(nr < r - 1e-18):
            r = nr; changed = True
        if not changed: break
    return r


# --------------------- SLSQP refinement (optional) ---------------------

def _pack(C, r):
    z = np.empty(3 * len(r), dtype=float)
    z[0::3], z[1::3], z[2::3] = C[:, 0], C[:, 1], r
    return z

def _unpack(z, n):
    zz = z.reshape(n, 3)
    return zz[:, :2].copy(), zz[:, 2].copy()

def _constraints_vec(z, n, eps=1e-12):
    zz = z.reshape(n, 3)
    x, y, r = zz[:, 0], zz[:, 1], zz[:, 2]
    gb = np.concatenate([x - r - eps, y - r - eps, 1 - (x + r) - eps, 1 - (y + r) - eps])
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    D = np.sqrt(dx * dx + dy * dy + 1e-30)
    G = D - (r[:, None] + r[None, :]) - eps
    iu, ju = np.triu_indices(n, 1)
    return np.concatenate([gb, G[iu, ju]])

def _final_repair(C, r, eps=1e-12, passes=4):
    C = np.clip(C, 0.0, 1.0)
    r = np.minimum(r, _border_bounds(C))
    n = len(r)
    for _ in range(passes):
        changed = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                d = float(np.hypot(C[i, 0] - C[j, 0], C[i, 1] - C[j, 1]))
                allow = max(0.0, d - eps)
                s = r[i] + r[j]
                if s > allow:
                    over = s - allow
                    if r[i] >= r[j]: r[i] = max(0.0, r[i] - over)
                    else: r[j] = max(0.0, r[j] - over)
                    changed = True
        if not changed: break
        r = np.minimum(r, _border_bounds(C))
    return C, r

def _opt_slsqp(C0, r0, eps=1e-12):
    try:
        from scipy.optimize import minimize
    except Exception:
        return C0, r0
    n = len(r0)
    z0 = _pack(C0, np.maximum(r0 - 1e-6, 0.0))
    bnds = [(0.0, 1.0)] * (3 * n)

    def f(z): return -np.sum(z[2::3])
    def jac(z):
        g = np.zeros_like(z); g[2::3] = -1.0; return g

    cons = [{'type': 'ineq', 'fun': lambda z: _constraints_vec(z, n, eps)}]
    res = minimize(f, z0, method='SLSQP', jac=jac, bounds=bnds, constraints=cons,
                   options={'maxiter': 900, 'ftol': 1e-10, 'disp': False})
    z = res.x if isinstance(res.x, np.ndarray) else z0
    C, r = _unpack(z, n)
    return _final_repair(C, r, eps=eps, passes=4)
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