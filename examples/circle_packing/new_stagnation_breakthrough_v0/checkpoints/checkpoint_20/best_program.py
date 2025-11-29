# EVOLVE-BLOCK-START
"""Joint center-and-radius optimization with SciPy SLSQP for n=26 circles.

We build a strong explicit initializer (5x5 grid + 1 interstitial with slight staggering),
then jointly optimize centers and radii to maximize the sum of radii, subject to:
- staying inside the unit square,
- pairwise non-overlap.

If SciPy is unavailable or the optimizer fails, we fall back to the explicit initializer.
"""
import numpy as np

try:
    from scipy.optimize import minimize, linprog
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


def _grid_plus_interstitial_centers():
    # 25 grid centers (spacing 0.2) with small stagger in alternate rows to unlock local improvements.
    base = 0.1 + 0.2 * np.arange(5)
    centers = []
    row_offsets = [0.0, 0.03, 0.0, 0.03, 0.0]
    for j, y in enumerate(base):
        off = row_offsets[j]
        for x in base:
            centers.append([min(1.0, max(0.0, x + off)), y])

    # One interstitial circle in a grid cell center, slightly offset for numerical slack
    centers.append([0.2 + 0.01, 0.2 + 0.01])
    return np.array(centers, dtype=float)


def _safe_radii_from_centers(centers, eps=1e-9):
    # Start with border constraints, then enforce non-overlap by greedy shrinking.
    n = len(centers)
    x = centers[:, 0]
    y = centers[:, 1]
    r = np.minimum.reduce([x, y, 1 - x, 1 - y]).astype(float)
    r = np.maximum(r, 0.0)
    changed = True
    it = 0
    while changed and it < 5:
        changed = False
        it += 1
        for i in range(n):
            xi, yi = centers[i]
            for j in range(i + 1, n):
                xj, yj = centers[j]
                d = np.hypot(xi - xj, yi - yj)
                s = r[i] + r[j]
                if s > d - eps:
                    # Shrink the larger one just enough
                    if r[i] >= r[j]:
                        new_ri = max(0.0, d - eps - r[j])
                        if new_ri < r[i] - 1e-15:
                            r[i] = new_ri
                            changed = True
                    else:
                        new_rj = max(0.0, d - eps - r[i])
                        if new_rj < r[j] - 1e-15:
                            r[j] = new_rj
                            changed = True
    # Final border clip with tiny slack
    r = np.minimum(r, np.minimum.reduce([x, y, 1 - x, 1 - y]) - eps)
    return np.maximum(r, 0.0)


def _lp_radii_fixed_centers(centers):
    # Solve max sum r_i subject to:
    #   r_i >= 0
    #   r_i <= x_i, r_i <= y_i, r_i <= 1-x_i, r_i <= 1-y_i
    #   r_i + r_j <= d_ij
    # This is a linear program in r.
    n = len(centers)
    if not _HAVE_SCIPY:
        return _safe_radii_from_centers(centers)
    x = centers[:, 0]
    y = centers[:, 1]
    border = np.minimum.reduce([x, y, 1 - x, 1 - y])
    # Build A_ub r <= b_ub
    rows = []
    rhs = []

    # Border constraints
    for i in range(n):
        a = np.zeros(n)
        a[i] = 1.0
        rows.append(a)
        rhs.append(border[i])

    # Pairwise constraints
    for i in range(n):
        xi, yi = x[i], y[i]
        for j in range(i + 1, n):
            d = np.hypot(xi - x[j], yi - y[j])
            a = np.zeros(n)
            a[i] = 1.0
            a[j] = 1.0
            rows.append(a)
            rhs.append(d)

    A_ub = np.array(rows, dtype=float)
    b_ub = np.array(rhs, dtype=float)
    c = -np.ones(n, dtype=float)  # maximize sum r -> minimize -sum r
    bounds = [(0.0, None)] * n

    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        if res.success and res.x is not None:
            r = np.array(res.x, dtype=float)
            r = np.maximum(r, 0.0)
            return r
    except Exception:
        pass
    return _safe_radii_from_centers(centers)


def _slsqp_optimize(centers_init, radii_init, maxiter=500, ftol=1e-9):
    if not _HAVE_SCIPY:
        return centers_init.copy(), radii_init.copy(), False

    n = len(centers_init)
    z0 = np.zeros(3 * n, dtype=float)
    for i in range(n):
        z0[3 * i:3 * i + 2] = centers_init[i]
        z0[3 * i + 2] = max(0.0, min(float(radii_init[i]), 1.0))

    def objective(z):
        # minimize -sum(r)
        return -np.sum(z[2::3])

    # Inequality constraints: g(z) >= 0 form
    def ineq_constraints(z):
        cons = []
        # border constraints
        for i in range(n):
            xi = z[3 * i]
            yi = z[3 * i + 1]
            ri = z[3 * i + 2]
            cons.append(xi - ri)         # ri <= xi
            cons.append(yi - ri)         # ri <= yi
            cons.append(1.0 - xi - ri)   # ri <= 1 - xi
            cons.append(1.0 - yi - ri)   # ri <= 1 - yi
        # pairwise non-overlap: dist^2 - (ri + rj)^2 >= 0
        for i in range(n):
            xi = z[3 * i]
            yi = z[3 * i + 1]
            ri = z[3 * i + 2]
            for j in range(i + 1, n):
                xj = z[3 * j]
                yj = z[3 * j + 1]
                rj = z[3 * j + 2]
                dx = xi - xj
                dy = yi - yj
                cons.append(dx * dx + dy * dy - (ri + rj) * (ri + rj))
        return np.array(cons, dtype=float)

    bounds = [(0.0, 1.0)] * (3 * n)  # x_i, y_i, r_i in [0,1]
    cons = {'type': 'ineq', 'fun': ineq_constraints}

    try:
        res = minimize(
            objective, z0, method='SLSQP',
            bounds=bounds, constraints=[cons],
            options={'maxiter': int(maxiter), 'ftol': float(ftol), 'disp': False}
        )
        if not res.success or res.x is None:
            return centers_init.copy(), radii_init.copy(), False
        z = np.array(res.x, dtype=float)
        centers = z.reshape(n, 3)[:, :2]
        radii = z[2::3].copy()
        return centers, radii, True
    except Exception:
        return centers_init.copy(), radii_init.copy(), False


def _postprocess_feasible(centers, radii, eps=1e-9):
    # Enforce all constraints robustly by shrinking radii minimally if needed.
    centers = np.clip(centers, 0.0, 1.0)
    x, y = centers[:, 0], centers[:, 1]
    r = np.array(radii, dtype=float)
    # Border
    border = np.minimum.reduce([x, y, 1 - x, 1 - y]) - eps
    r = np.minimum(r, border)
    r = np.maximum(r, 0.0)
    # Pairwise
    n = len(r)
    changed = True
    it = 0
    while changed and it < 8:
        changed = False
        it += 1
        for i in range(n):
            xi, yi = x[i], y[i]
            for j in range(i + 1, n):
                d = np.hypot(xi - x[j], yi - y[j])
                s = r[i] + r[j]
                if s > d - eps:
                    if r[i] >= r[j]:
                        new_ri = max(0.0, d - eps - r[j])
                        if new_ri < r[i] - 1e-15:
                            r[i] = new_ri
                            changed = True
                    else:
                        new_rj = max(0.0, d - eps - r[i])
                        if new_rj < r[j] - 1e-15:
                            r[j] = new_rj
                            changed = True
    # Final clip
    r = np.minimum(r, np.minimum.reduce([x, y, 1 - x, 1 - y]) - eps)
    return centers, np.maximum(r, 0.0)


def construct_packing():
    # Step 1: explicit initializer
    centers0 = _grid_plus_interstitial_centers()
    # LP optimal radii for fixed centers (feasible and strong start)
    r0 = _lp_radii_fixed_centers(centers0)

    # Step 2: joint center-and-radius continuous optimization (breakthrough idea)
    centers_opt, radii_opt, ok = _slsqp_optimize(centers0, r0, maxiter=600, ftol=1e-10)

    # Step 3: robust feasibility postprocess and choose best available result
    c1, r1 = _postprocess_feasible(centers0, r0)
    s1 = float(np.sum(r1))

    c2, r2 = _postprocess_feasible(centers_opt, radii_opt)
    s2 = float(np.sum(r2))

    if ok and s2 >= s1 - 1e-12:
        return c2, r2, s2
    else:
        return c1, r1, s1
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