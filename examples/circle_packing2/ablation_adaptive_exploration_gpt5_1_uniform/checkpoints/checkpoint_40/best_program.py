# EVOLVE-BLOCK-START
"""Explicit constructor for 26-circle packing: 5x5 grid of radius 0.1 plus one central gap circle."""
from math import sqrt

def construct_packing():
    # Base 5x5 grid with radius 0.1 (touching neighbors and boundaries)
    r_big = 0.1
    xs = (0.1, 0.3, 0.5, 0.7, 0.9)
    centers = [[x, y] for y in xs for x in xs]
    radii = [r_big] * 25

    # One additional circle in the central square gap formed by four 0.1 circles
    # Maximum radius is sqrt((0.2)^2/2) - 0.1 = sqrt(0.02) - 0.1
    r_small = sqrt(0.02) - r_big  # exact; tangent to the four neighbors
    centers.append([0.4, 0.4])
    radii.append(r_small)

    return centers, radii, sum(radii)

def compute_max_radii(_):
    # Interface compatibility only; not used for this explicit constructor.
    return None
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
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    centers = np.array(centers, dtype=float)
    radii = np.array(radii, dtype=float)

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