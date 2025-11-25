# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""
import numpy as np


def construct_packing():
    # 25-circle square lattice (r=0.1) plus one extra in a central cell "hole"
    r = 0.1
    xs = r + 2 * r * np.arange(5)
    centers = np.array([[x, y] for y in xs for x in xs], dtype=float)  # 25 points
    centers = np.vstack([centers, [2 * r, 2 * r]])  # add 26th in a hole (0.2, 0.2)

    radii = compute_max_radii(centers)
    return centers, radii, float(np.sum(radii))


def compute_max_radii(centers, max_iter=200, eps=1e-12):
    n = centers.shape[0]
    # Upper bounds from borders
    x, y = centers[:, 0], centers[:, 1]
    b = np.minimum.reduce([x, y, 1 - x, 1 - y])
    r = b.copy()

    # Pairwise distances
    diff = centers[:, None, :] - centers[None, :, :]
    D = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(D, np.inf)  # ignore self

    # Enforce r_i + r_j <= d_ij by reducing only the larger radius (sum-maximizing)
    for _ in range(max_iter):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                d = D[i, j]
                s = r[i] + r[j]
                if s > d:
                    if r[i] >= r[j]:
                        new = max(0.0, d - r[j]) - eps
                        if new < r[i] - eps:
                            r[i] = max(0.0, new)
                            changed = True
                    else:
                        new = max(0.0, d - r[i]) - eps
                        if new < r[j] - eps:
                            r[j] = max(0.0, new)
                            changed = True
        if not changed:
            break
    # Final clip to border bounds
    r = np.minimum(r, b)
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