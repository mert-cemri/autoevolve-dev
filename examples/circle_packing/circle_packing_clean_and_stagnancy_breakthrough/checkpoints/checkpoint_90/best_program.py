# EVOLVE-BLOCK-START
"""Fast deterministic constructor for n=26: explicit seeds + LP radii + light SLSQP refinement.

Design:
- Three explicit center layouts capturing hex-like cores and edge fillers:
    1) 5x5 grid with slight row staggering + 1 interstitial (26 total).
    2) Tight hex core (5 rows: 5/4/5/4/5) + 3 top fillers (26 total).
    3) Hex lattice clipped to square (first 26 points).
- For each seed: solve LP to maximize sum radii with fixed centers; then run a bounded SLSQP
  joint refinement (centers and radii) under exact constraints; robust feasibility repair.
- Return the best feasible packing across seeds. This avoids slow global solvers and timeouts.
"""
import numpy as np
try:
    from scipy.optimize import linprog, minimize
    _SP = True
except Exception:
    _SP = False

# ---- Seeds ----
def _seed_grid_staggered():
    b = 0.1 + 0.2 * np.arange(5)
    off = [0.0, 0.03, 0.0, 0.03, 0.0]
    C = [[np.clip(x + off[j], 0.0, 1.0), y] for j, y in enumerate(b) for x in b]
    C.append([0.61, 0.59])
    return np.array(C, float)

def _seed_hex_core_top():
    s3 = np.sqrt(3.0); r0 = 0.1 - 1e-4; dx, dy = 2 * r0, s3 * r0
    C = []
    for k in range(5):
        y = r0 + k * dy
        xs = [r0 + i * dx for i in range(5)] if k % 2 == 0 else [2 * r0 + i * dx for i in range(4)]
        for x in xs: C.append([x, y])
    gap = 1.0 - (r0 + 4 * dy)
    re = max(0.0, (gap * gap) / (2.0 * (gap + r0)) - 1e-4)
    yt = 1.0 - re
    for x in (2 * r0, 4 * r0, 8 * r0): C.append([x, yt])
    return np.array(C, float)

def _seed_hex_clip(n=26, s=0.19):
    h = (np.sqrt(3.0) / 2.0) * s; m = s / 2.0
    C, y, row = [], m, 0
    while y <= 1 - m + 1e-12 and len(C) < n:
        x = m + (0.0 if row % 2 == 0 else s / 2.0)
        while x <= 1 - m + 1e-12 and len(C) < n:
            C.append([x, y]); x += s
        row += 1; y += h
    while len(C) < n:
        t = (len(C) + 1) / (n + 1); C.append([t, 0.5])
    return np.array(C, float)

# ---- Radii with fixed centers (LP or greedy fallback) ----
def _lp_radii(C):
    C = np.asarray(C, float); n = C.shape[0]
    x, y = C[:, 0], C[:, 1]
    B = np.minimum.reduce([x, y, 1 - x, 1 - y])
    if not _SP: return _greedy(C, B)
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    rows, rhs = [], []
    for i in range(n):
        for j in range(i + 1, n):
            a = np.zeros(n); a[i] = 1.0; a[j] = 1.0
            rows.append(a); rhs.append(D[i, j])
    A = np.array(rows, float) if rows else np.zeros((0, n))
    b = np.array(rhs, float) if rhs else np.zeros((0,))
    try:
        res = linprog(-np.ones(n), A_ub=A, b_ub=b, bounds=[(0.0, float(B[i])) for i in range(n)], method='highs')
        if getattr(res, "success", False) and res.x is not None:
            return np.clip(np.asarray(res.x, float), 0.0, B)
    except Exception:
        pass
    return _greedy(C, B)

def _greedy(C, B=None):
    C = np.asarray(C, float); x, y = C[:, 0], C[:, 1]
    if B is None: B = np.minimum.reduce([x, y, 1 - x, 1 - y])
    r = np.array(B, float); n = len(r)
    for _ in range(5):
        ch = False
        for i in range(n):
            xi, yi = C[i]
            for j in range(i + 1, n):
                d = float(np.hypot(xi - C[j, 0], yi - C[j, 1])); s = r[i] + r[j]
                if s > d:
                    if r[i] >= r[j]:
                        nr = max(0.0, d - r[j]); 
                        if nr < r[i]: r[i] = nr; ch = True
                    else:
                        nr = max(0.0, d - r[i]);
                        if nr < r[j]: r[j] = nr; ch = True
        r = np.minimum(r, B)
        if not ch: break
    return np.maximum(r, 0.0)

# ---- Light SLSQP joint refinement ----
def _slsqp(C0, R0, it=600, ft=1e-10):
    if not _SP: return C0.copy(), R0.copy(), False
    n = len(R0); z = np.zeros(3 * n, float)
    for i in range(n):
        z[3 * i:3 * i + 2] = C0[i]; z[3 * i + 2] = max(0.0, min(1.0, R0[i]))
    def f(z): return -np.sum(z[2::3])
    def g(z):
        cons = []
        for i in range(n):
            xi, yi, ri = z[3 * i], z[3 * i + 1], z[3 * i + 2]
            cons += [xi - ri, yi - ri, 1.0 - xi - ri, 1.0 - yi - ri]
        for i in range(n):
            xi, yi, ri = z[3 * i], z[3 * i + 1], z[3 * i + 2]
            for j in range(i + 1, n):
                xj, yj, rj = z[3 * j], z[3 * j + 1], z[3 * j + 2]
                dx, dy = xi - xj, yi - yj
                cons.append(dx * dx + dy * dy - (ri + rj) * (ri + rj))
        return np.array(cons, float)
    try:
        res = minimize(f, z, method='SLSQP', bounds=[(0.0, 1.0)] * (3 * n),
                       constraints=[{'type': 'ineq', 'fun': g}],
                       options={'maxiter': int(it), 'ftol': float(ft), 'disp': False})
        if not getattr(res, "success", False) or res.x is None: return C0.copy(), R0.copy(), False
        Z = np.asarray(res.x, float); return Z.reshape(n, 3)[:, :2], Z[2::3].copy(), True
    except Exception:
        return C0.copy(), R0.copy(), False

# ---- Feasibility repair ----
def _fix(C, R, eps=1e-9, it=8):
    C = np.clip(np.asarray(C, float), 0.0, 1.0)
    x, y = C[:, 0], C[:, 1]
    B = np.minimum.reduce([x, y, 1 - x, 1 - y]) - eps
    R = np.minimum(np.maximum(np.asarray(R, float), 0.0), np.maximum(0.0, B))
    n = len(R)
    for _ in range(it):
        ch = False
        for i in range(n):
            xi, yi = C[i]
            for j in range(i + 1, n):
                d = float(np.hypot(xi - C[j, 0], yi - C[j, 1]))
                s = R[i] + R[j]
                if s > d - eps:
                    ex = s - (d - eps); dsh = 0.5 * ex
                    ni, nj = max(0.0, R[i] - dsh), max(0.0, R[j] - dsh)
                    if ni < R[i] - 1e-15 or nj < R[j] - 1e-15: R[i], R[j], ch = ni, nj, True
        R = np.minimum(R, np.maximum(0.0, B))
        if not ch: break
    return C, np.maximum(R, 0.0)

# ---- Main ----
def construct_packing():
    seeds = [_seed_grid_staggered(), _seed_hex_core_top(), _seed_hex_clip(26, 0.19)]
    best = (None, None, -1.0)
    for C0 in seeds:
        r0 = _lp_radii(C0); c1, r1 = _fix(C0, r0); s1 = float(np.sum(r1))
        c2, r2, ok = _slsqp(c1, r1, it=700, ft=1e-10); c2, r2 = _fix(c2, r2); s2 = float(np.sum(r2))
        if s2 > best[2] + 1e-12: best = (c2, r2, s2)
        if s1 > best[2] + 1e-12: best = (c1, r1, s1)
    return best[0].astype(float), best[1].astype(float), float(best[2])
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