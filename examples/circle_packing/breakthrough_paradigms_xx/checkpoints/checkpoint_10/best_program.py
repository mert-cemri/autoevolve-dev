# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""
import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    that attempts to maximize the sum of their radii.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
        centers: np.array of shape (26, 2) with (x, y) coordinates
        radii: np.array of shape (26) with radius of each circle
        sum_of_radii: Sum of all radii
    """
    n = 26
    centers = np.zeros((n, 2))

    # Deterministic constructor: 5x5 rectilinear grid plus one extra at a cell center.
    # Grid chosen to approximate near-hex spacing while keeping good border clearance.
    m = 0.10  # margin from square borders
    nx = ny = 5
    dx = (1 - 2 * m) / (nx - 1)
    dy = (1 - 2 * m) / (ny - 1)
    xs = m + np.arange(nx) * dx
    ys = m + np.arange(ny) * dy

    k = 0
    for y in ys:
        for x in xs:
            centers[k] = [x, y]
            k += 1

    # Extra circle located at the center of the lower-left grid cell.
    centers[k] = [xs[0] + dx / 2.0, ys[0] + dy / 2.0]

    radii = compute_max_radii(centers)
    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii


def compute_max_radii(centers, tol=1e-12, max_iter=1000):
    """
    Compute the maximum possible radii for each circle position
    such that they don't overlap and stay within the unit square.

    This solves the LP:
        maximize sum r_i
        subject to 0 <= r_i <= b_i (border)
                   r_i + r_j <= d_ij (non-overlap)
    by monotone constraint propagation to the greatest fixed point.

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates

    Returns:
        np.array of shape (n) with radius of each circle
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
                    # Reduce the larger radius minimally to satisfy the constraint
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

    # Final clamp to avoid tiny negatives
    r = np.clip(r, 0.0, None)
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