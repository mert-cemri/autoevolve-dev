# EVOLVE-BLOCK-START
"""Deterministic multi-seed constructor with LP radii and SLSQP joint refinement (n=26).

We provide three explicit center layouts:
  1) 5x5 grid with slight row staggering + 1 interstitial (26 total).
  2) Tight hex core (5 rows: 5/4/5/4/5) + 3 top fillers (26 total).
  3) Hexagonal lattice clipped to the unit square (first 26 points).

For each seed we:
  - Solve an LP for optimal radii with fixed centers (max sum r).
  - Jointly refine centers and radii via SLSQP under exact constraints.
  - Postprocess to enforce feasibility robustly.

We return the best feasible arrangement across seeds.
"""
import numpy as np

try:
    from scipy.optimize import linprog, minimize
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


# ---------- Seeds ----------
def _seed_grid_staggered():
    base = 0.1 + 0.2 * np.arange(5)
    centers = []
    row_off = [0.0, 0.03, 0.0, 0.03, 0.0]
    for j, y in enumerate(base):
        off = row_off[j]
        for x in base:
            centers.append([np.clip(x + off, 0.0, 1.0), y])
    centers.append([0.6 + 0.01, 0.6 - 0.01])  # interstitial with tiny offset
    return np.array(centers, dtype=float)


def _seed_hex_core_top():
    s3 = np.sqrt(3.0)
    r0 = 0.1 - 1e-4  # slight slack
    dx, dy = 2.0 * r0, s3 * r0
    centers = []
    # 5,4,5,4,5 rows
    for k in range(5):
        y = r0 + k * dy
        xs = ([r0 + i * dx for i in range(5)] if k % 2 == 0
              else [2 * r0 + i * dx for i in range(4)])
        for x in xs:
            centers.append([x, y])
    # Top fillers above mid-gaps; radius from tangent constraint to nearest top row
    C = 1.0 - (r0 + 4.0 * dy)
    re = max(0.0, (C * C) / (2.0 * (C + r0)) - 1e-4)
    y_top = 1.0 - re
    for x in [2 * r0, 4 * r0, 8 * r0]:
        centers.append([x, y_top])
    return np.array(centers, dtype=float)


def _seed_hex_clip(n=26, spacing=0.19):
    s = float(spacing)
    h = (np.sqrt(3.0) / 2.0) * s
    m = s / 2.0
    centers = []
    row = 0
    y = m
    while y <= 1.0 - m + 1e-12 and len(centers) < n:
        off = 0.0 if (row % 2 == 0) else s / 2.0
        x = m + off
        while x <= 1.0 - m + 1e-12 and len(centers) < n:
            centers.append([x, y])
            x += s
        row += 1
        y += h
    # If short, fill along vertical midline (rare)
    while len(centers) < n:
        t = (len(centers) + 1) / (n + 1)
        centers.append([t, 0.5])
    return np.array(centers, dtype=float)


# ---------- Radii for fixed centers ----------
def _lp_radii_fixed_centers(centers):
    n = centers.shape[0]
    x, y = centers[:, 0], centers[:, 1]
    border = np.minimum.reduce([x, y, 1 - x, 1 - y])
    if not _HAVE_SCIPY:
        return _greedy_radii(centers, border)
    # Pairwise constraints
    d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    rows = []
    rhs = []
    for i in range(n):
        for j in range(i + 1, n):
            a = np.zeros(n); a[i] = 1.0; a[j] = 1.0
            rows.append(a); rhs.append(d[i, j])
    A_ub = np.array(rows, dtype=float) if rows else np.zeros((0, n), dtype=float)
    b_ub = np.array(rhs, dtype=float) if rhs else np.zeros((0,), dtype=float)
    c = -np.ones(n, dtype=float)
    bounds = [(0.0, float(b)) for b in border]
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        if res.success and res.x is not None:
            r = np.clip(np.asarray(res.x, dtype=float), 0.0, border)
            return r
    except Exception:
        pass
    return _greedy_radii(centers, border)


def _greedy_radii(centers, border=None):
    n = centers.shape[0]
    if border is None:
        x, y = centers[:, 0], centers[:, 1]
        border = np.minimum.reduce([x, y, 1 - x, 1 - y])
    r = np.array(border, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.hypot(*(centers[i] - centers[j])))
            s = r[i] + r[j]
            if s > d:
                if r[i] >= r[j]:
                    r[i] = max(0.0, d - r[j])
                else:
                    r[j] = max(0.0, d - r[i])
    return np.maximum(r, 0.0)


# ---------- Joint optimization ----------
def _slsqp_optimize(centers, radii, maxiter=700, ftol=1e-10):
    if not _HAVE_SCIPY:
        return centers.copy(), radii.copy(), False
    n = centers.shape[0]
    z0 = np.zeros(3 * n, dtype=float)
    for i in range(n):
        z0[3 * i:3 * i + 2] = centers[i]
        z0[3 * i + 2] = max(0.0, min(float(radii[i]), 1.0))

    def obj(z):  # minimize -sum r
        return -np.sum(z[2::3])

    def ineq(z):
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
        return np.array(cons, dtype=float)

    bounds = [(0.0, 1.0)] * (3 * n)
    try:
        res = minimize(obj, z0, method='SLSQP',
                       bounds=bounds, constraints=[{'type': 'ineq', 'fun': ineq}],
                       options={'maxiter': int(maxiter), 'ftol': float(ftol), 'disp': False})
        if not res.success or res.x is None:
            return centers.copy(), radii.copy(), False
        z = np.array(res.x, dtype=float)
        C = z.reshape(n, 3)[:, :2]
        R = z[2::3].copy()
        return C, R, True
    except Exception:
        return centers.copy(), radii.copy(), False


# ---------- Feasibility repair ----------
def _postprocess(centers, radii, eps=1e-9):
    C = np.clip(np.asarray(centers, dtype=float), 0.0, 1.0)
    x, y = C[:, 0], C[:, 1]
    R = np.maximum(np.asarray(radii, dtype=float), 0.0)
    border = np.minimum.reduce([x, y, 1 - x, 1 - y]) - eps
    R = np.minimum(R, border)
    n = len(R)
    changed = True
    it = 0
    while changed and it < 10:
        changed = False
        it += 1
        for i in range(n):
            xi, yi = C[i]
            for j in range(i + 1, n):
                d = np.hypot(xi - C[j, 0], yi - C[j, 1])
                s = R[i] + R[j]
                if s > d - eps:
                    if R[i] >= R[j]:
                        ni = max(0.0, d - eps - R[j])
                        if ni < R[i] - 1e-15:
                            R[i] = ni; changed = True
                    else:
                        nj = max(0.0, d - eps - R[i])
                        if nj < R[j] - 1e-15:
                            R[j] = nj; changed = True
    R = np.minimum(R, np.minimum.reduce([x, y, 1 - x, 1 - y]) - eps)
    return C, np.maximum(R, 0.0)


# ---------- Main constructor ----------
def construct_packing():
    seeds = [
        _seed_grid_staggered(),
        _seed_hex_core_top(),
        _seed_hex_clip(26, spacing=0.19),
    ]

    best = None
    best_sum = -1.0

    for centers0 in seeds:
        r0 = _lp_radii_fixed_centers(centers0)
        c1, r1 = _postprocess(centers0, r0)
        s1 = float(np.sum(r1))

        c_opt, r_opt, ok = _slsqp_optimize(c1, r1, maxiter=800, ftol=1e-10)
        c2, r2 = _postprocess(c_opt, r_opt)
        s2 = float(np.sum(r2))

        if s2 > best_sum + 1e-12:
            best, best_sum = (c2, r2), s2
        if s1 > best_sum + 1e-12:
            best, best_sum = (c1, r1), s1

    centers, radii = best
    return centers, radii, float(best_sum)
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
    visualize(centers, radii)