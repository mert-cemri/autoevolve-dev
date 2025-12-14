# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles (explicit hexagonal layout)"""
import numpy as np


def construct_packing():
    """
    Construct an explicit 26-circle packing in a unit square using a hexagonal row layout.
    We use 6 staggered rows with counts [4,5,4,5,4,4], all circles having the same radius r.
    Rows are spaced by dy = sqrt(3)*r; horizontally adjacent centers are 2r apart.
    """
    n = 26
    rows = 6
    counts = [4, 5, 4, 5, 4, 4]  # total = 26
    sqrt3 = np.sqrt(3.0)
    r = 1.0 / (2.0 + (rows - 1) * sqrt3)  # vertical limiting radius
    dy = sqrt3 * r

    centers = np.zeros((n, 2))
    k = 0
    for j, c in enumerate(counts):
        y = r + j * dy
        # Ensure 5-count rows start at x=r (wider rows get the tighter bound),
        # and adjacent rows are staggered by r for hex contact.
        start = r if (c == 5) else (2 * r if j % 2 == 0 else r)
        for i in range(c):
            centers[k] = (start + 2 * r * i, y)
            k += 1

    radii = np.full(n, r)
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
    visualize(centers, radii)