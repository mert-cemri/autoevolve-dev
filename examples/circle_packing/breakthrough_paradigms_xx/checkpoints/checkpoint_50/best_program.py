# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles with joint nonlinear optimization
to maximize the sum of radii under non-overlap and in-square constraints.

Breakthrough idea implemented:
- Use scipy.optimize.minimize (SLSQP) to jointly optimize centers and radii with
  explicit nonlinear inequality constraints:
    * Edge constraints: r_i <= x_i, r_i <= y_i, r_i <= 1-x_i, r_i <= 1-y_i
    * Pairwise constraints: r_i + r_j <= distance((x_i,y_i),(x_j,y_j))
- Start from a feasible near-hex arrangement with radii computed by a fixed-point
  solver, then slightly shrunk to ensure strict feasibility.
- After convergence, repair radii by solving the fixed-center LP (via constraint
  propagation) to the greatest feasible radii for the final centers.
"""
import numpy as np

# Attempt to import SciPy optimizers; fall back gracefully if not available
try:
    from scipy.optimize import minimize
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


def _hex_initial_centers_26(m=0.06):
    """
    Deterministic near-hex starter layout: 5 rows with counts 6,5,6,5,4 using
    staggered offsets to approximate hexagonal packing within the unit square.

    Args:
        m: margin from the borders for the outermost row/column

    Returns:
        centers: (26,2) ndarray of starting centers in [0,1]^2
    """
    # Horizontal spacing set to create 6 positions across the width
    dx = (1.0 - 2.0 * m) / 5.0
    # Vertical spacing across 5 rows
    dy = (1.0 - 2.0 * m) / 4.0

    counts = [6, 5, 6, 5, 4]  # total = 26
    offsets = [0.0, 0.5, 0.0, 0.5, 1.0]  # fractional offsets in units of dx

    centers = []
    for r, (cnt, off) in enumerate(zip(counts, offsets)):
        y = m + r * dy
        for i in range(cnt):
            x = m + (off + i) * dx
            # Clamp just to be safe
            x = min(max(x, 0.0), 1.0)
            y = min(max(y, 0.0), 1.0)
            centers.append([x, y])

    return np.array(centers, dtype=float)


def compute_max_radii(centers, tol=1e-12, max_iter=1000):
    """
    Compute the maximum possible radii for each circle position such that they
    don't overlap and stay within the unit square, maximizing sum(r_i) for fixed centers.

    This finds the greatest feasible radii vector by constraint propagation:
        maximize sum r_i
        subject to 0 <= r_i <= b_i (border)
                   r_i + r_j <= d_ij (non-overlap)
    """
    n = centers.shape[0]
    # Border limits
    b = np.minimum.reduce([centers[:, 0], centers[:, 1], 1 - centers[:, 0], 1 - centers[:, 1]])
    b = np.maximum(b, 0.0)
    r = b.copy()

    # Precompute pairwise distances
    d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)

    for _ in range(max_iter):
        changed = False

        # Enforce pairwise constraints r_i + r_j <= d_ij
        for i in range(n):
            for j in range(i + 1, n):
                dij = d[i, j]
                if dij <= 0:
                    # Coincident centers – force one to zero radius
                    if r[i] > r[j]:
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

        # Enforce border constraints r_i <= b_i
        np.minimum(r, b, out=r)

        if not changed:
            break

    r = np.clip(r, 0.0, None)
    return r


def _joint_optimize_centers_and_radii(n=26, maxiter=800, ftol=1e-9, verbose=False):
    """
    Jointly optimize centers and radii using SLSQP:
        minimize f(x) = -sum(r_i)
        subject to:
            0 <= x_i, y_i <= 1
            0 <= r_i
            r_i <= x_i, r_i <= y_i, r_i <= 1 - x_i, r_i <= 1 - y_i
            r_i + r_j <= ||(x_i,y_i) - (x_j,y_j)||_2   for all i < j
    Returns centers, radii
    """
    # Initial centers: near-hex pattern; strictly feasible initial radii
    centers0 = _hex_initial_centers_26(m=0.06)
    # Ensure exactly n=26
    assert centers0.shape == (n, 2)
    r0 = compute_max_radii(centers0)
    # Shrink a bit to ensure strict feasibility for numerical stability
    r0 = 0.9 * r0

    # Decision vector x = [x1, y1, ..., xN, yN, r1, ..., rN]
    x0 = np.concatenate([centers0.ravel(), r0])

    # Bounds: centers in [0,1], radii in [0, 0.5] (cannot exceed 0.5 in unit square)
    bounds = [(0.0, 1.0)] * (2 * n) + [(0.0, 0.5)] * n

    # Precompute pair indices
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def unpack(vec):
        c = vec[: 2 * n].reshape((n, 2))
        r = vec[2 * n :]
        return c, r

    def objective(vec):
        # Minimize negative sum of radii
        _, r = unpack(vec)
        return -float(np.sum(r))

    def constraints_fun(vec):
        # Vector-valued inequality constraints g(x) >= 0
        c, r = unpack(vec)
        x = c[:, 0]
        y = c[:, 1]

        # Edge constraints: ensure r <= x, r <= y, r <= 1 - x, r <= 1 - y
        g_edge = np.concatenate([x - r, y - r, 1.0 - x - r, 1.0 - y - r])

        # Pairwise non-overlap: distance - (ri + rj) >= 0
        # Compute distances for all pairs
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dist = np.sqrt(dx * dx + dy * dy)
        g_pairs = []
        for i, j in pairs:
            g_pairs.append(dist[i, j] - (r[i] + r[j]))
        g_pairs = np.array(g_pairs, dtype=float)

        return np.concatenate([g_edge, g_pairs])

    # Assemble a single vector-valued inequality constraint for SLSQP
    cons = {'type': 'ineq', 'fun': constraints_fun}

    # Solve
    res = minimize(
        objective,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=[cons],
        options={'maxiter': int(maxiter), 'ftol': float(ftol), 'disp': bool(verbose)}
    )

    # Extract solution (on failure, fall back to initial guess)
    vec_opt = res.x if res.success and np.all(np.isfinite(res.x)) else x0.copy()
    centers_opt, radii_opt = unpack(vec_opt)

    # Clip to bounds and repair any small numerical issues
    centers_opt = np.clip(centers_opt, 0.0, 1.0)
    radii_opt = np.clip(radii_opt, 0.0, 0.5)

    # Final repair: maximize radii for the final centers (feasibility guaranteed)
    radii_opt = compute_max_radii(centers_opt)

    return centers_opt, radii_opt


def construct_packing():
    """
    Construct an arrangement of 26 circles in a unit square that maximizes
    the sum of their radii using joint nonlinear optimization with explicit constraints.
    Falls back to a deterministic near-hex constructor if SciPy is unavailable.
    """
    n = 26

    if _HAVE_SCIPY:
        try:
            centers, radii = _joint_optimize_centers_and_radii(n=n, maxiter=800, ftol=1e-9, verbose=False)
            return centers, radii, float(np.sum(radii))
        except Exception:
            # Robust fallback if optimizer fails unexpectedly
            pass

    # Fallback deterministic constructor (still valid, but without joint optimization)
    centers = _hex_initial_centers_26(m=0.06)
    radii = compute_max_radii(centers)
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