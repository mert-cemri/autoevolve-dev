# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles using joint nonlinear optimization"""
import numpy as np

def _hex_initial_centers(n=26):
    # 6 staggered rows: counts sum to 26
    row_counts = [5, 4, 5, 4, 5, 3]
    m = len(row_counts)
    # Vertical-limited spacing
    s_v = 1.0 / (1.0 + (m - 1) * (np.sqrt(3.0) / 2.0))
    # Horizontal-limited spacing: s <= (1 - offset)/(c+1) with offset in {0, s/2}
    # For odd rows with offset s/2, this becomes s <= 1/(c+1.5)
    s_h = np.inf
    for j, c in enumerate(row_counts):
        if j % 2 == 0:
            s_h = min(s_h, 1.0 / (c + 1.0))
        else:
            s_h = min(s_h, 1.0 / (c + 1.5))
    s = 0.98 * min(s_v, s_h)
    r = 0.5 * s
    dy = (np.sqrt(3.0) / 2.0) * s
    centers = []
    for j, c in enumerate(row_counts):
        y = r + j * dy
        offset = 0.0 if (j % 2 == 0) else s / 2.0
        for i in range(c):
            x = r + offset + i * s
            centers.append([x, y])
    centers = np.array(centers, dtype=float)
    # Clamp within the unit square margins by tiny epsilon
    eps = 1e-9
    centers[:, 0] = np.clip(centers[:, 0], r + eps, 1 - r - eps)
    centers[:, 1] = np.clip(centers[:, 1], r + eps, 1 - r - eps)
    return centers

def _feasible_small_radii(centers):
    n = len(centers)
    x = centers[:, 0]
    y = centers[:, 1]
    b = np.minimum.reduce([x, y, 1 - x, 1 - y])
    # Pairwise distances
    d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    with np.errstate(invalid="ignore"):
        d[d == 0] = np.inf
    dmin = np.min(d[np.isfinite(d)]) if np.isfinite(d).any() else 1.0
    # Strictly feasible small radii (respect borders and pairwise)
    r0 = np.minimum(0.45 * b, 0.25 * dmin)
    r0 = np.maximum(r0, 1e-6)
    return r0

def construct_packing():
    """
    Construct an arrangement of 26 circles in a unit square by solving a
    single joint nonlinear program over centers and radii:
      maximize sum(r_i) subject to
        0 <= x_i,y_i <= 1
        0 <= r_i <= 0.5
        r_i <= x_i, r_i <= 1-x_i, r_i <= y_i, r_i <= 1-y_i
        r_i + r_j <= ||(x_i,y_i) - (x_j,y_j)|| for all i<j
    Uses scipy.optimize.minimize with trust-constr or SLSQP as fallback.
    """
    n = 26
    centers0 = _hex_initial_centers(n)
    r0 = _feasible_small_radii(centers0)

    # Decision vector x = [x1,y1, ..., xn,yn, r1,...,rn]
    x0 = np.concatenate([centers0.ravel(), r0])

    # Objective: minimize -sum(r)
    def obj(z):
        r = z[2 * n :]
        return -float(np.sum(r))

    # Vectorized inequality constraints fun(z) >= 0
    # Border constraints: xi - ri >= 0, 1 - xi - ri >= 0, yi - ri >= 0, 1 - yi - ri >= 0
    def border_fun(z):
        xy = z[: 2 * n].reshape(n, 2)
        r = z[2 * n :]
        xi = xy[:, 0]
        yi = xy[:, 1]
        g = np.empty(4 * n, dtype=float)
        g[0::4] = xi - r
        g[1::4] = 1.0 - xi - r
        g[2::4] = yi - r
        g[3::4] = 1.0 - yi - r
        return g

    # Pairwise non-overlap: ||ci - cj|| - (ri + rj) >= 0 for all i<j
    # Precompute index pairs
    idx_i, idx_j = np.triu_indices(n, k=1)
    def pair_fun(z):
        xy = z[: 2 * n].reshape(n, 2)
        r = z[2 * n :]
        diff = xy[idx_i] - xy[idx_j]
        d = np.sqrt((diff[:, 0] ** 2) + (diff[:, 1] ** 2))
        return d - (r[idx_i] + r[idx_j])

    # Bounds: centers in [0,1], radii in [0,0.5]
    lb = np.zeros(2 * n + n, dtype=float)
    ub = np.ones(2 * n + n, dtype=float)
    ub[: 2 * n] = 1.0
    ub[2 * n :] = 0.5

    # Optimize
    used_solver = None
    result = None
    try:
        from scipy.optimize import minimize, Bounds, NonlinearConstraint
        bnds = Bounds(lb, ub)
        cons = [
            NonlinearConstraint(border_fun, 0.0, np.inf),
            NonlinearConstraint(pair_fun, 0.0, np.inf),
        ]
        # trust-constr often handles many constraints robustly
        result = minimize(
            obj,
            x0,
            method="trust-constr",
            jac="2-point",
            hess=None,
            bounds=bnds,
            constraints=cons,
            options={"maxiter": 1000, "verbose": 0, "xtol": 1e-10, "gtol": 1e-10},
        )
        used_solver = "trust-constr"
        # Fallback to SLSQP if not successful
        if not result.success:
            result = minimize(
                obj,
                x0,
                method="SLSQP",
                bounds=list(zip(lb, ub)),
                constraints=(
                    {"type": "ineq", "fun": border_fun},
                    {"type": "ineq", "fun": pair_fun},
                ),
                options={"maxiter": 1000, "ftol": 1e-9, "disp": False},
            )
            used_solver = "SLSQP"
    except Exception:
        # SciPy unavailable: fall back to deterministic constructor
        centers = centers0
        radii = compute_max_radii(centers0)
        return centers, radii, float(np.sum(radii))

    z = result.x if result is not None else x0
    # Extract and clip
    centers_opt = z[: 2 * n].reshape(n, 2)
    radii_opt = z[2 * n :]

    # Clip to bounds to be extra-safe
    centers_opt = np.clip(centers_opt, 0.0, 1.0)
    # Enforce border limits
    border = np.minimum.reduce(
        [centers_opt[:, 0], centers_opt[:, 1], 1 - centers_opt[:, 0], 1 - centers_opt[:, 1]]
    )
    radii_opt = np.clip(radii_opt, 0.0, border)

    # Final feasibility polish: recompute max radii for these centers
    radii_final = compute_max_radii(centers_opt)
    sum_radii = float(np.sum(radii_final))
    return centers_opt, radii_final, sum_radii


def compute_max_radii(centers, tol=1e-12, max_iter=1000):
    """
    Compute the maximum possible radii for fixed centers such that they don't overlap
    and stay within the unit square by monotone constraint propagation to the greatest fixed point:
        maximize sum r_i
        s.t. 0 <= r_i <= b_i, and r_i + r_j <= d_ij
    """
    n = centers.shape[0]
    b = np.minimum.reduce([centers[:, 0], centers[:, 1], 1 - centers[:, 0], 1 - centers[:, 1]])
    b = np.maximum(b, 0.0)
    r = b.copy()

    d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)

    for _ in range(max_iter):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                dij = d[i, j]
                if dij <= 0:
                    if r[i] >= r[j]:
                        if r[i] > tol:
                            r[i] = 0.0
                            changed = True
                    else:
                        if r[j] > tol:
                            r[j] = 0.0
                            changed = True
                    continue
                excess = r[i] + r[j] - dij
                if excess > tol:
                    if r[i] >= r[j]:
                        new_ri = max(0.0, dij - r[j])
                        if new_ri < r[i] - tol:
                            r[i] = new_ri
                            changed = True
                    else:
                        new_rj = max(0.0, dij - r[i])
                        if new_rj < r[j] - tol:
                            r[j] = new_rj
                            changed = True
        np.minimum(r, b, out=r)
        if not changed:
            break
    return np.clip(r, 0.0, None)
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