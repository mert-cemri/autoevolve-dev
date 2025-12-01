# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles: 25 grid circles (r=0.1) + 1 extra in a grid hole."""
import numpy as np


def construct_packing():
    # 25 circles on a 5x5 square grid, each radius 0.1 (tangent to neighbors and borders)
    Rb = 0.1
    xs = np.linspace(Rb, 1 - Rb, 5)
    ys = np.linspace(Rb, 1 - Rb, 5)
    grid = np.array([[x, y] for y in ys for x in xs], dtype=float)
    radii = np.full(25, Rb, dtype=float)

    # One additional circle centered in a grid "hole" between four big circles
    # Distance to each of the four nearby centers is sqrt(2)*Rb, so the max extra radius is:
    Rs = np.sqrt(2) * Rb - Rb
    extra_center = np.array([[2 * Rb, 2 * Rb]], dtype=float)  # (0.2, 0.2), symmetric hole works similarly

    centers = np.vstack([grid, extra_center])
    radii = np.concatenate([radii, [Rs]])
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