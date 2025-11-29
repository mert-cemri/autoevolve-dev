# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""
import numpy as np


def construct_packing():
    """
    Construct an explicit arrangement of 26 circles in a unit square.
    We place a tight 5x5 square grid of radius 0.1 (touching without overlap)
    and add one tiny circle near the corner to reach n=26 while preserving validity.

    Returns:
        Tuple of (centers, radii, sum_of_radii)
    """
    centers = np.zeros((26, 2))
    radii = np.zeros(26)

    # 25 circles in a 5x5 grid with spacing 0.2 and radius 0.1
    k = 0
    for i in range(5):
        for j in range(5):
            centers[k] = [0.1 + 0.2 * i, 0.1 + 0.2 * j]
            radii[k] = 0.1
            k += 1

    # 26th circle: very small, tucked near a corner so it doesn't force shrinkage
    centers[25] = [0.01, 0.01]
    radii[25] = 0.01  # within border distance and safely clear of neighbors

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
        ax.text(center[0], center[1], str(i), ha="center", va="center", fontsize=8)

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # AlphaEvolve improved this to 2.635

    # Uncomment to visualize:
    visualize(centers, radii)