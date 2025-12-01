# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""
import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    via a near-hexagonal layered blueprint: 5-5-6-5-5 circles per row.
    Rows are spaced at y = 0.1, 0.3, 0.5, 0.7, 0.9. Five-wide rows use
    x = 0.1..0.9 step 0.2, the six-wide row uses x = 1/12..11/12 step 1/6.
    This yields nearest-neighbor distances of 0.2 for 5-wide rows and 1/6
    for the 6-wide row, leading to radii 0.1 and 1/12 respectively and a
    total sum near 2.5 while maintaining non-overlap and boundary feasibility.
    """
    rows = [5, 5, 6, 5, 5]
    y_levels = [0.1, 0.3, 0.5, 0.7, 0.9]

    centers = []
    for cnt, y in zip(rows, y_levels):
        if cnt == 5:
            xs = np.linspace(0.1, 0.9, 5)
        else:  # cnt == 6
            xs = np.linspace(1.0 / 12.0, 1.0 - 1.0 / 12.0, 6)
        for x in xs:
            centers.append([x, y])
    centers = np.array(centers, dtype=float)

    radii = compute_max_radii(centers)
    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii


def compute_max_radii(centers):
    """
    Compute feasible radii using half nearest-neighbor distance and border limits.
    """
    x = centers[:, 0]
    y = centers[:, 1]
    border = np.minimum(np.minimum(x, 1.0 - x), np.minimum(y, 1.0 - y))

    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    d2 = dx * dx + dy * dy
    np.fill_diagonal(d2, np.inf)
    nn = np.sqrt(np.min(d2, axis=1))

    r = np.minimum(border, 0.5 * nn)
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