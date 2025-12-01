# EVOLVE-BLOCK-START
import numpy as np

def construct_packing():
    # Explicit 26-circle constructor:
    # - 25 circles on a 5x5 square grid with spacing 0.2 (target equal radius ~0.1)
    # - 1 additional small circle centered in a grid hole to harvest leftover space
    n = 26
    centers = np.zeros((n, 2), dtype=float)

    R = 0.10
    step = 2 * R  # 0.2
    xs = R + step * np.arange(5)  # [0.1, 0.3, 0.5, 0.7, 0.9]
    ys = xs.copy()

    # Place the 25 grid centers
    idx = 0
    for y in ys:
        for x in xs:
            centers[idx] = [x, y]
            idx += 1

    # Place the extra circle at the center of one grid hole
    # Choose the central hole between (0.5,0.5),(0.7,0.5),(0.5,0.7),(0.7,0.7)
    centers[idx] = [xs[2] + R, ys[2] + R]  # (0.6, 0.6)

    # Assign radii explicitly: 25 large with 0.10, and 1 small computed to be tangent
    radii = np.zeros(n, dtype=float)
    radii[:25] = R

    # Compute feasible radius for the extra circle (tangent to existing ones and inside square)
    x, y = centers[25]
    border_limit = min(x, y, 1 - x, 1 - y)
    dists = np.sqrt(np.sum((centers[:25] - centers[25])**2, axis=1))
    pair_limits = dists - radii[:25]
    r_extra = max(0.0, min(border_limit, np.min(pair_limits)))
    radii[25] = r_extra

    return centers, radii, float(np.sum(radii))


def compute_max_radii(centers, max_iter=2000, tol=1e-12):
    # A conservative feasibility projector (not used by the constructor above),
    # kept for compatibility and possible future use.
    n = centers.shape[0]
    x = centers[:, 0]; y = centers[:, 1]
    border = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))

    # Start from half of nearest distance (safe-ish initial guess), clipped by borders
    D = np.sqrt(((centers[:, None, :] - centers[None, :, :])**2).sum(axis=2))
    D[np.arange(n), np.arange(n)] = np.inf
    r = 0.5 * np.min(D, axis=1)
    r = np.minimum(r, border)
    r = np.maximum(r, 0.0)

    # Iteratively enforce non-overlap by shrinking only as needed
    for _ in range(max_iter):
        changed = False

        # Enforce borders
        new_r = np.minimum(r, border)
        if np.any(new_r + tol < r):
            r = new_r
            changed = True

        # Enforce pairwise constraints r_i + r_j <= D_ij
        for i in range(n):
            for j in range(i + 1, n):
                s = r[i] + r[j]
                dij = D[i, j]
                if s > dij + tol:
                    excess = s - dij
                    # Prefer shrinking the circle with larger current radius
                    if r[i] >= r[j]:
                        r[i] = max(0.0, r[i] - excess)
                    else:
                        r[j] = max(0.0, r[j] - excess)
                    changed = True

        if not changed:
            break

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