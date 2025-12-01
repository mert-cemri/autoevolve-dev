# EVOLVE-BLOCK-START
"""
Joint SLSQP optimization for n=26 circles in the unit square maximizing sum of radii.
Breakthrough idea implemented: scipy.optimize.minimize with nonlinear inequality constraints
to jointly optimize centers and radii from a feasible constructor initialization.
"""
import numpy as np

def _grid_25_plus_one_initial(eps=1e-3):
    """Feasible initialization: 5x5 grid with r≈0.1 and one interstitial circle."""
    r_big = 0.1 - eps
    xs = r_big + 2.0 * r_big * np.arange(5, dtype=float)
    centers = [[x, y] for y in xs for x in xs]  # 25
    # Interstitial circle at the center of the middle cell
    centers.append([4.0 * r_big, 4.0 * r_big])
    centers = np.asarray(centers, dtype=float)

    r_small = r_big * (np.sqrt(2.0) - 1.0) - 1e-4
    radii = np.full(26, r_big, dtype=float)
    radii[-1] = max(r_small, 1e-6)
    return centers, radii


def _unpack(z, n):
    x = z[0:2*n:2]
    y = z[1:2*n:2]
    r = z[2*n:]
    return x, y, r


def _objective(z, n):
    # Minimize negative sum of radii == maximize sum of radii
    r = z[2*n:]
    return -np.sum(r)


def _objective_jac(z, n):
    # Gradient: zeros for x,y; -1 for r entries
    grad = np.zeros_like(z)
    grad[2*n:] = -1.0
    return grad


def _ineq_bounds(z, n):
    # For each i: x_i - r_i >= 0; 1 - (x_i + r_i) >= 0; y_i - r_i >= 0; 1 - (y_i + r_i) >= 0
    x, y, r = _unpack(z, n)
    return np.concatenate([
        x - r,
        1.0 - (x + r),
        y - r,
        1.0 - (y + r),
    ])


def _ineq_pairs(z, n):
    # For each pair i<j: (x_i-x_j)^2 + (y_i-y_j)^2 - (r_i + r_j)^2 >= 0
    x, y, r = _unpack(z, n)
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    d2 = dx*dx + dy*dy
    sr = r[:, None] + r[None, :]
    g = d2 - sr*sr
    iu, ju = np.triu_indices(n, k=1)
    return g[iu, ju]


def _feasible(x, y, r, tol=-1e-10):
    n = len(r)
    # Bounds inside square by radius
    if np.any(x - r < tol) or np.any(1.0 - (x + r) < tol) or np.any(y - r < tol) or np.any(1.0 - (y + r) < tol):
        return False
    # Pairwise
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    d2 = dx*dx + dy*dy
    sr = r[:, None] + r[None, :]
    np.fill_diagonal(d2, np.inf)
    if np.any(d2 - sr*sr < tol):
        return False
    return True


def _optimize_from_initial(centers0, radii0, maxiter=1200):
    try:
        from scipy.optimize import minimize
    except Exception:
        return None  # scipy not available

    n = len(radii0)
    z0 = np.empty(2*n + n, dtype=float)
    z0[0:2*n:2] = centers0[:, 0]
    z0[1:2*n:2] = centers0[:, 1]
    z0[2*n:] = radii0

    # Variable bounds: x,y in [0,1]; r in [0, 0.5]
    bnds = [(0.0, 1.0)] * (2*n) + [(0.0, 0.5)] * n

    cons = [
        {'type': 'ineq', 'fun': lambda z: _ineq_bounds(z, n)},
        {'type': 'ineq', 'fun': lambda z: _ineq_pairs(z, n)},
    ]

    res = minimize(
        fun=lambda z: _objective(z, n),
        x0=z0,
        method='SLSQP',
        jac=lambda z: _objective_jac(z, n),
        bounds=bnds,
        constraints=cons,
        options={'ftol': 1e-9, 'maxiter': maxiter, 'disp': False}
    )

    if not res.success and res.status not in (0, 9):  # 9: iteration limit
        # Even if not success, attempt to use the result if feasible
        pass

    z = np.asarray(res.x, dtype=float)
    x, y, r = _unpack(z, n)

    # Clip tiny negatives due to numerical noise
    r = np.clip(r, 0.0, 0.5)
    x = np.clip(x, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)

    if not _feasible(x, y, r, tol=-1e-8):
        return None

    centers = np.stack([x, y], axis=1)
    return centers, r


def construct_packing():
    """
    Returns centers (n,2), radii (n,), sum_radii maximizing sum via SLSQP with
    nonlinear constraints. Falls back to explicit constructor if optimizer unavailable
    or yields infeasible result.
    """
    # Feasible explicit initialization
    centers0, radii0 = _grid_25_plus_one_initial(eps=1e-3)

    # Try SLSQP joint optimization
    opt = _optimize_from_initial(centers0, radii0, maxiter=1200)

    if opt is None:
        # Fallback: deterministic explicit layout
        centers, radii = centers0, radii0
    else:
        centers, radii = opt
        # If optimization failed to improve sum, keep the better of the two
        sum_opt = float(np.sum(radii))
        sum_init = float(np.sum(radii0))
        if sum_opt + 1e-12 < sum_init:
            centers, radii = centers0, radii0

    return centers, radii, float(np.sum(radii))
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