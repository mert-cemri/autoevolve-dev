# EVOLVE-BLOCK-START
"""Constructor for n=26 circle packing in a unit square (explicit staggered rows + fast radius solver)."""
import numpy as np

def construct_packing():
    """
    Deterministically place 26 centers using a compact staggered (hex-like) row layout,
    then maximize radii for fixed centers via a simple, monotone coordinate relaxation.
    Returns: centers (26,2), radii (26,), sum_radii (float).
    """
    n = 26
    # Two strong row patterns for n=26 and a tiny deterministic param set
    row_patterns = ([5, 6, 5, 5, 5], [5, 6, 4, 6, 5])
    params = [(0.02, 0.96), (0.015, 1.0), (0.01, 0.96)]  # (margin, hx_scale)

    best_sum = -1.0
    best_centers = None
    best_radii = None

    for rows in row_patterns:
        for margin, hx_scale in params:
            centers = _build_centers(rows, margin, hx_scale)
            radii = _maximize_radii_fixed_centers(centers)
            s = float(np.sum(radii))
            if s > best_sum:
                best_sum, best_centers, best_radii = s, centers, radii

    return best_centers, best_radii, best_sum


def _build_centers(rows, margin, hx_scale):
    """
    Build centers for staggered rows, centered horizontally and vertically.
    Vertical spacing is hex: vy = (sqrt(3)/2) * hx.
    """
    sqrt3 = np.sqrt(3.0)
    max_cols = max(rows)
    hx = (1.0 - 2.0 * margin) / (max_cols - 1) * hx_scale
    vy = (sqrt3 / 2.0) * hx
    H = vy * (len(rows) - 1)
    y0 = 0.5 - 0.5 * H

    centers = []
    for r, cnt in enumerate(rows):
        y = y0 + r * vy
        w = hx * (cnt - 1) if cnt > 1 else 0.0
        x0 = 0.5 - 0.5 * w
        # Optional gentle row staggering: shift odd rows by hx/2 if it doesn't exceed bounds
        x0 += (0.5 * hx) if (r % 2 == 1 and cnt < max_cols) else 0.0
        for c in range(cnt):
            x = x0 + c * hx
            centers.append([min(max(x, margin), 1.0 - margin), min(max(y, margin), 1.0 - margin)])

    centers = np.array(centers, dtype=float)
    # Ensure exactly 26 points (patterns already sum to 26)
    if centers.shape[0] > 26:
        centers = centers[:26].copy()
    return centers


def _maximize_radii_fixed_centers(centers, max_iter=1000, tol=1e-12):
    """
    Maximize radii r subject to:
      0 <= r_i <= border_i
      r_i + r_j <= ||c_i - c_j|| for all i != j
    Coordinate relaxation: r := min(border, min_j (D_ij - r_j)) until convergence.
    """
    n = centers.shape[0]
    xs, ys = centers[:, 0], centers[:, 1]
    border = np.minimum.reduce([xs, ys, 1 - xs, 1 - ys])
    border = np.maximum(border, 0.0)

    # Pairwise distances
    D = np.sqrt(np.maximum(0.0, ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)))
    np.fill_diagonal(D, np.inf)

    # Initialize radii conservatively
    nearest = np.min(D, axis=1)
    r = np.minimum(border, 0.5 * nearest)
    r = np.maximum(r, 0.0)

    for _ in range(max_iter):
        r_old = r.copy()
        # allowed[i] = min(border[i], min_j (D[i,j] - r[j]))
        allowed = np.minimum(border, np.min(D - r[None, :], axis=1))
        r = np.maximum(allowed, 0.0)
        if np.max(np.abs(r - r_old)) < tol:
            break

    # Final safety trim for any tiny violations
    for i in range(n):
        for j in range(i + 1, n):
            dij = D[i, j]
            if r[i] + r[j] > dij:
                if r[i] >= r[j]:
                    r[i] = max(0.0, dij - r[j])
                else:
                    r[j] = max(0.0, dij - r[i])
    r = np.minimum(r, border)
    return r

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
        circle = Circle(center, radius, alpha=0.6, edgecolor='k')
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center", fontsize=8)

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # Uncomment to visualize:
    # visualize(centers, radii)