# EVOLVE-BLOCK-START
"""Explicit 26-circle constructor: 5x5 grid of r=0.1 plus one optimal small circle in a grid void."""
import numpy as np

def construct_packing():
    # Base grid: 25 circles of radius 0.1 on a 5x5 lattice, tangent to each other and the square.
    r = 0.1
    xs = 0.1 + 0.2 * np.arange(5)
    X, Y = np.meshgrid(xs, xs)
    grid_centers = np.stack([X.ravel(), Y.ravel()], axis=1)

    # One additional circle centered at a void between four grid circles.
    # Its maximal radius is (sqrt(2)-1)*r; subtract a tiny epsilon for robust non-overlap.
    void_center = np.array([[0.6, 0.6]])
    small_r = (np.sqrt(2) - 1) * r - 1e-6

    centers = np.vstack([grid_centers, void_center])
    radii = np.concatenate([np.full(25, r), [small_r]])
    return centers, radii, radii.sum()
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