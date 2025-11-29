# EVOLVE-BLOCK-START
"""Improved deterministic constructor for n=26 circle packing in a unit square.
Searches a small deterministic family of staggered/hex-like layouts and picks the
one giving the largest sum of radii (radii maximized for fixed centers via fast
coordinate relaxation)."""
import numpy as np

def construct_packing():
    n = 26
    # candidate row patterns that sum to 26
    row_patterns = [[6,5,5,5,5], [5,6,5,5,5], [5,5,6,5,5]]
    # deterministic parameter grid (reasonable, compact)
    margins = np.linspace(0.005, 0.05, 6)        # distance from square edges
    hx_scales = np.linspace(0.88, 1.05, 8)       # horizontal spacing scale
    vy_scales = np.linspace(0.96, 1.04, 5)       # vertical spacing tweak
    offsets = [0.0, 0.5]                         # row staggering fraction

    best_sum = -1.0
    best_centers = None
    best_r = None

    for rows in row_patterns:
        max_cols = max(rows)
        for margin in margins:
            for hx_s in hx_scales:
                for vy_s in vy_scales:
                    for off in offsets:
                        centers = _build_centers(rows, margin, hx_s, vy_s, off)
                        if centers.shape[0] != n:
                            continue
                        r = _maximize_radii_fixed_centers(centers)
                        s = float(np.sum(r))
                        if s > best_sum:
                            best_sum, best_centers, best_r = s, centers, r

    return best_centers, best_r, best_sum

def _build_centers(rows, margin, hx_scale, vy_scale, stagger_frac):
    sqrt3 = np.sqrt(3.0)
    max_cols = max(rows)
    # compute base hx from available width
    if max_cols <= 1:
        return np.zeros((0,2))
    hx = (1.0 - 2.0 * margin) / (max_cols - 1) * hx_scale
    vy = (sqrt3 / 2.0) * hx * vy_scale
    H = vy * (len(rows) - 1)
    y0 = 0.5 - 0.5 * H
    pts = []
    for r, cnt in enumerate(rows):
        y = y0 + r * vy
        w = hx * (cnt - 1) if cnt > 1 else 0.0
        x0 = 0.5 - 0.5 * w
        # stagger some rows by fraction of hx when they have fewer cols than max
        if (r % 2 == 1) and (cnt < max_cols):
            x0 += stagger_frac * hx
        for c in range(cnt):
            x = x0 + c * hx
            # clamp to margin..1-margin to avoid numerical border violations
            x = min(max(x, margin), 1.0 - margin)
            yy = min(max(y, margin), 1.0 - margin)
            pts.append([x, yy])
    pts = np.array(pts, dtype=float)
    if pts.shape[0] > 26:
        pts = pts[:26].copy()
    return pts

def _maximize_radii_fixed_centers(centers, max_iter=2000, tol=1e-12):
    n = centers.shape[0]
    if n == 0:
        return np.array([])
    xs, ys = centers[:,0], centers[:,1]
    border = np.minimum.reduce([xs, ys, 1 - xs, 1 - ys])
    border = np.maximum(border, 0.0)
    # pairwise distances
    diff = centers[:,None,:] - centers[None,:,:]
    D = np.sqrt(np.maximum(0.0, (diff**2).sum(axis=2)))
    np.fill_diagonal(D, np.inf)
    nearest = np.min(D, axis=1)
    r = np.minimum(border, 0.5 * nearest)
    r = np.maximum(r, 0.0)

    for _ in range(max_iter):
        r_old = r.copy()
        # allowed: for each i, min(border[i], min_j (D_ij - r_j))
        allowed = np.min(D - r[None,:], axis=1)
        allowed = np.minimum(allowed, border)
        # ensure non-negative
        r = np.maximum(allowed, 0.0)
        if np.max(np.abs(r - r_old)) < tol:
            break

    # final pairwise trim to remove any tiny violations
    for i in range(n):
        for j in range(i+1, n):
            dij = D[i,j]
            if r[i] + r[j] > dij:
                # reduce the larger one slightly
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