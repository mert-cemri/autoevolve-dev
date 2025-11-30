# EVOLVE-BLOCK-START
"""Trust-constr optimized constructor for packing 26 circles in a unit square.

Breakthrough idea implemented:
- Single scipy.optimize.minimize call with method='trust-constr'
- NonlinearConstraint for all pairwise non-overlap constraints with analytic sparse Jacobian
- NonlinearConstraint for border constraints (each circle within the square) with analytic sparse Jacobian
- Bounds on variables and strictly feasible initialization
- Objective: maximize sum of radii (minimize negative sum)
"""
import numpy as np

# SciPy imports used by the breakthrough idea
from scipy.optimize import minimize, NonlinearConstraint, Bounds
from scipy.sparse import coo_matrix


def _hex_initial_centers(n):
    """Deterministic 26-center hex grid initializer within [0,1]^2."""
    r_grid = 1.0 / (2.0 + 5.0 * np.sqrt(3.0))  # ~0.0937: fits 6 staggered rows
    s, h = 2 * r_grid, np.sqrt(3.0) * r_grid

    centers = []
    for row in range(6):
        y = r_grid + row * h
        x0 = r_grid if (row % 2 == 0) else 2 * r_grid
        x = x0
        # generate 5 or 4 per row
        while x <= 1.0 - r_grid + 1e-12:
            centers.append((x, y))
            x += s
    centers = np.array(centers, dtype=float)
    # We typically get 27 points; drop the last to get exactly 26
    if centers.shape[0] > n:
        centers = centers[:n]
    return centers


def _strict_feasible_radii(centers, margin=1e-4):
    """Compute strictly feasible radii for given centers."""
    x, y = centers[:, 0], centers[:, 1]
    border = np.minimum.reduce([x, y, 1 - x, 1 - y])
    # Pairwise distances
    D = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    nn = D.min(axis=1)
    # Feasible radii: half nearest neighbor distance and border, then apply margin
    r = np.minimum(border, 0.5 * nn) - margin
    r = np.clip(r, 1e-8, 0.5)
    return r


def construct_packing():
    """
    Optimize positions and radii of 26 circles using trust-constr with analytic Jacobians.
    Returns:
        centers: (26, 2) float array
        radii: (26,) float array
        sum_radii: float
    """
    n = 26
    dim = 3 * n
    eps = 1e-8  # safety margin in constraints to ensure strict feasibility

    # Initial strictly feasible guess
    centers0 = _hex_initial_centers(n)
    r0 = _strict_feasible_radii(centers0, margin=5e-4)
    x0 = np.empty(dim, dtype=float)
    x0[0::3] = centers0[:, 0]
    x0[1::3] = centers0[:, 1]
    x0[2::3] = r0

    # Objective: maximize sum(r_i) -> minimize -sum(r_i)
    def fun(x):
        return -np.sum(x[2::3])

    # Analytic gradient of objective
    def jac_fun(x):
        g = np.zeros_like(x)
        g[2::3] = -1.0
        return g

    # Bounds for variables: 0 <= x_i,y_i <= 1; r_i in [rmin, 0.5]
    rmin = 1e-8
    lb = np.zeros(dim)
    ub = np.ones(dim)
    lb[2::3] = rmin
    ub[2::3] = 0.5
    bnds = Bounds(lb, ub)

    # Precompute all unordered pairs (i, j), i < j
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m_pairs = len(pairs)

    # Pairwise non-overlap constraints: (xi-xj)^2 + (yi-yj)^2 - (ri+rj)^2 >= eps
    def pairs_fun(x):
        xv = x[0::3]
        yv = x[1::3]
        rv = x[2::3]
        out = np.empty(m_pairs, dtype=float)
        for k, (i, j) in enumerate(pairs):
            dx = xv[i] - xv[j]
            dy = yv[i] - yv[j]
            s = rv[i] + rv[j]
            out[k] = dx * dx + dy * dy - s * s
        return out

    def pairs_jac(x):
        xv = x[0::3]
        yv = x[1::3]
        rv = x[2::3]
        # Each constraint has 6 nonzeros
        rows = np.empty(6 * m_pairs, dtype=int)
        cols = np.empty(6 * m_pairs, dtype=int)
        data = np.empty(6 * m_pairs, dtype=float)
        idx = 0
        for k, (i, j) in enumerate(pairs):
            dx = xv[i] - xv[j]
            dy = yv[i] - yv[j]
            rs = rv[i] + rv[j]
            # d/dx_i
            rows[idx] = k; cols[idx] = 3 * i; data[idx] = 2.0 * dx; idx += 1
            # d/dy_i
            rows[idx] = k; cols[idx] = 3 * i + 1; data[idx] = 2.0 * dy; idx += 1
            # d/dr_i
            rows[idx] = k; cols[idx] = 3 * i + 2; data[idx] = -2.0 * rs; idx += 1
            # d/dx_j
            rows[idx] = k; cols[idx] = 3 * j; data[idx] = -2.0 * dx; idx += 1
            # d/dy_j
            rows[idx] = k; cols[idx] = 3 * j + 1; data[idx] = -2.0 * dy; idx += 1
            # d/dr_j
            rows[idx] = k; cols[idx] = 3 * j + 2; data[idx] = -2.0 * rs; idx += 1
        return coo_matrix((data, (rows, cols)), shape=(m_pairs, dim))

    pair_cons = NonlinearConstraint(
        pairs_fun, lb=np.full(m_pairs, eps), ub=np.inf, jac=pairs_jac
    )

    # Border constraints for each circle i:
    # g1_i = x_i - r_i >= eps
    # g2_i = y_i - r_i >= eps
    # g3_i = 1 - x_i - r_i >= eps
    # g4_i = 1 - y_i - r_i >= eps
    m_border = 4 * n

    def border_fun(x):
        xv = x[0::3]
        yv = x[1::3]
        rv = x[2::3]
        out = np.empty(m_border, dtype=float)
        # x - r
        out[0:n] = xv - rv
        # y - r
        out[n:2 * n] = yv - rv
        # 1 - x - r
        out[2 * n:3 * n] = 1.0 - xv - rv
        # 1 - y - r
        out[3 * n:4 * n] = 1.0 - yv - rv
        return out

    def border_jac(x):
        rows = []
        cols = []
        data = []
        # For each i, add entries for the four constraints
        for i in range(n):
            xi = 3 * i
            yi = 3 * i + 1
            ri = 3 * i + 2
            # g1_i = x_i - r_i
            rows += [i, i]
            cols += [xi, ri]
            data += [1.0, -1.0]
            # g2_i = y_i - r_i
            rows += [n + i, n + i]
            cols += [yi, ri]
            data += [1.0, -1.0]
            # g3_i = 1 - x_i - r_i
            rows += [2 * n + i, 2 * n + i]
            cols += [xi, ri]
            data += [-1.0, -1.0]
            # g4_i = 1 - y_i - r_i
            rows += [3 * n + i, 3 * n + i]
            cols += [yi, ri]
            data += [-1.0, -1.0]
        return coo_matrix((np.array(data), (np.array(rows), np.array(cols))), shape=(m_border, dim))

    border_cons = NonlinearConstraint(
        border_fun, lb=np.full(m_border, eps), ub=np.inf, jac=border_jac
    )

    # Solve with trust-constr
    res = minimize(
        fun, x0,
        method='trust-constr',
        jac=jac_fun,
        bounds=bnds,
        constraints=[pair_cons, border_cons],
        options={'maxiter': 10000, 'gtol': 1e-10, 'xtol': 1e-12, 'barrier_tol': 1e-12, 'verbose': 0}
    )

    x_opt = res.x.copy()

    # Final tiny feasibility polish: conservative shrink to eliminate any residual violations
    centers = np.stack([x_opt[0::3], x_opt[1::3]], axis=1)
    radii = x_opt[2::3].copy()

    def enforce_feasible(centers_, r_, passes=2, safety=5e-9):
        n_ = centers_.shape[0]
        for _ in range(passes):
            # border limits
            x = centers_[:, 0]; y = centers_[:, 1]
            border_ub = np.minimum.reduce([x, y, 1 - x, 1 - y]) - safety
            border_ub = np.maximum(border_ub, rmin)
            # pairwise limits
            D = np.linalg.norm(centers_[:, None, :] - centers_[None, :, :], axis=2)
            np.fill_diagonal(D, np.inf)
            for i in range(n_):
                # allowed by neighbors
                allowed = border_ub[i]
                # d_ij - r_j
                tmp = D[i] - r_
                allowed = min(allowed, np.min(tmp))
                r_[i] = min(r_[i], max(rmin, allowed - safety))
        return r_

    radii = enforce_feasible(centers, radii, passes=2, safety=5e-9)

    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii


def compute_max_radii(centers):
    """
    Compatibility helper: compute border-limited radii (no pairwise checks).
    """
    x = centers[:, 0]
    y = centers[:, 1]
    return np.minimum.reduce([x, y, 1 - x, 1 - y])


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