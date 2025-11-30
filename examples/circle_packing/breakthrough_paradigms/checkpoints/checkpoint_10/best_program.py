# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""
import numpy as np


def construct_packing():
    """
    Construct an explicit hexagonal-lattice arrangement of 26 equal circles
    inside the unit square. The layout uses 6 staggered rows (hexagonal packing)
    with radius chosen to exactly fit vertically; horizontally rows alternate
    between 5 and 4 circles. We remove one site from a 5-circle row to yield 26.

    Returns:
        centers: (26, 2) array of (x, y) centers in [0,1]^2
        radii: (26,) array of radii
        sum_of_radii: float, sum of all radii
    """
    # Hexagonal spacing parameters
    r = 1.0 / (2.0 + 5.0 * np.sqrt(3.0))  # fits 6 rows: r + 5*sqrt(3)*r <= 1 - r
    h = np.sqrt(3.0) * r

    centers_list = []
    # Build 6 staggered rows: counts alternate 5 and 4 (total 27),
    # then drop one position from the 5th row (k=4) to get 26.
    for k in range(6):
        y = r + k * h
        if k % 2 == 0:
            xs = r + 2 * r * np.arange(5)  # 5 per even row
        else:
            xs = 2 * r + 2 * r * np.arange(4)  # 4 per odd row

        for idx, x in enumerate(xs):
            # Remove one site from the 5th row (even row k=4), last position
            if k == 4 and (len(xs) == 5) and idx == 4:
                continue
            centers_list.append((x, y))

    # Ensure exactly 26 circles
    centers = np.array(centers_list[:26], dtype=float)
    radii = np.full(26, r, dtype=float)
    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii


def compute_max_radii(centers):
    """
    Provided for compatibility; not used by the constructor above.
    Returns conservative radii limited by borders only (no pairwise shrink).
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
    visualize(centers, radii)