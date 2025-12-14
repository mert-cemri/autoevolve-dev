# EVOLVE-BLOCK-START
"""Explicit constructor for n=26 circles: 5x5 tangent grid (r=0.1) plus one in a central void."""
import numpy as np

def construct_packing():
    # 25 circles in a 5x5 square grid, tangent horizontally/vertically with r=0.1
    r_big = 0.1
    xs = [0.1, 0.3, 0.5, 0.7, 0.9]
    centers = [(x, y) for y in xs for x in xs]

    # One additional circle in an interior void (equidistant from four neighbors)
    # Its maximum radius is sqrt((0.1)^2+(0.1)^2) - 0.1
    centers.append((0.2, 0.2))
    r_small = (2 * (0.1 ** 2)) ** 0.5 - r_big

    centers = np.array(centers, dtype=float)
    radii = np.array([r_big] * 25 + [r_small], dtype=float)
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