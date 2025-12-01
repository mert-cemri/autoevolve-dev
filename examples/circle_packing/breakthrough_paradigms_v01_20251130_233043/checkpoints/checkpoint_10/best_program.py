# EVOLVE-BLOCK-START
"""Explicit 26-circle packing: 5x5 grid of r=0.1 plus one extra in a square gap."""
import numpy as np

def construct_packing():
    # 25 circles: square grid, radius r=0.1, centers at 0.1,0.3,0.5,0.7,0.9
    r = 0.1
    xs = np.linspace(r, 1 - r, 5)
    ys = xs.copy()
    centers = np.array([[x, y] for y in ys for x in xs], dtype=float)

    # 1 extra circle: centered in a grid cell gap (e.g., between four circles near bottom-left)
    extra_center = np.array([xs[0] + r, ys[0] + r])  # (0.2, 0.2)
    centers = np.vstack([centers, extra_center])

    # Radii: 25 of r, plus the largest that fits in the square gap: r*(sqrt(2)-1)
    extra_r = r * (np.sqrt(2.0) - 1.0)
    radii = np.concatenate([np.full(25, r), [extra_r]])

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