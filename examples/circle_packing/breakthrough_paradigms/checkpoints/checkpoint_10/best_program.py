# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles (explicit layout)"""
import numpy as np


def construct_packing():
    """
    Construct an explicit arrangement of 26 circles in a unit square.

    Layout strategy:
    - Four rows of 5 circles with radius r5 ≈ 0.1
    - One row of 6 circles with radius r6 ≈ 1/12
    Rows are vertically separated so adjacent rows either touch or have slack,
    guaranteeing no overlap and all circles inside the unit square.

    Returns:
        centers: (26,2) array of (x,y) centers
        radii: (26,) array of radii
        sum_of_radii: float sum of radii
    """
    n = 26
    eps = 1e-4
    r5 = 0.1 - eps
    r6 = 1.0 / 12.0 - eps

    centers = np.zeros((n, 2))
    radii = np.zeros(n)

    # Four rows of 5 with radius r5, equally spaced horizontally and vertically
    xs5 = [r5 + 2 * r5 * i for i in range(5)]
    ys5 = [r5 + 2 * r5 * j for j in range(4)]  # ~0.1, 0.3, 0.5, 0.7
    k = 0
    for y in ys5:
        for x in xs5:
            centers[k] = (x, y)
            radii[k] = r5
            k += 1

    # One top row of 6 with radius r6, placed at y = 1 - r6
    xs6 = [r6 + 2 * r6 * i for i in range(6)]
    y6 = 1.0 - r6
    for x in xs6:
        centers[k] = (x, y6)
        radii[k] = r6
        k += 1

    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii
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