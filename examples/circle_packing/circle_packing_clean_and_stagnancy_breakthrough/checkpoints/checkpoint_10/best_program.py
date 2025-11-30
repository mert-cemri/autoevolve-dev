# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles (explicit hex + edge fillers)"""
import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square
    using a near-hexagonal lattice of equal circles plus three
    carefully placed edge circles to boost the sum of radii.

    Returns:
        centers: np.array of shape (26, 2)
        radii:   np.array of shape (26,)
        sum_of_radii: float
    """
    centers = []
    radii = []

    # Base hex-like lattice parameters
    r0 = 0.0999  # main circle radius (slightly below 0.1 to give numerical slack)
    dx = 2 * r0
    dy = np.sqrt(3) * r0

    # y-levels for 5 rows
    for k in range(5):
        y = r0 + k * dy
        if k % 2 == 0:
            # 5 centers: x = r0, r0+2r0, ..., r0+8r0
            xs = [r0 + i * dx for i in range(5)]
        else:
            # 4 centers: x = 2r0, 4r0, 6r0, 8r0
            xs = [2 * r0 + i * dx for i in range(4)]
        for x in xs:
            centers.append([x, y])
            radii.append(r0)

    # We now have 23 circles. Add 3 edge fillers near the top border
    # placed in mid-gaps above the top (k=4) row to exploit unused space.
    re = 0.0695  # edge filler radius chosen to clear neighbors and borders
    y_top = 1.0 - re
    xs_extra = [2 * r0, 6 * r0, 8 * r0]  # midpoints between top-row neighbors
    for x in xs_extra:
        centers.append([x, y_top])
        radii.append(re)

    centers = np.array(centers, dtype=float)
    radii = np.array(radii, dtype=float)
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
    print(f"Sum of radii: {sum_radii:.6f}")
    # AlphaEvolve improved this to 2.635

    # Uncomment to visualize:
    visualize(centers, radii)