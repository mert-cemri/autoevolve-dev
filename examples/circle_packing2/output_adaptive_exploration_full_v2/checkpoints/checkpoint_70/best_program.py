# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles.

This explicit constructor places 25 equal circles of radius 0.1 on a 5x5 square grid,
plus one additional small circle fitted in an interstitial hole. All circles lie within
the unit square and do not overlap.

Sum of radii ≈ 25*0.1 + 0.1*(sqrt(2)-1) ≈ 2.541421356.
"""
import numpy as np


def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square.

    Returns:
        centers: np.array of shape (26, 2) with (x, y) coordinates in [0,1]
        radii: np.array of shape (26,) with radii
        sum_radii: float, sum of all radii
    """
    # Base radius and 5x5 grid coordinates (tangent horizontally/vertically)
    R = 0.1
    coords = np.linspace(R, 1 - R, 5)  # [0.1, 0.3, 0.5, 0.7, 0.9]
    gx, gy = np.meshgrid(coords, coords)
    grid_centers = np.column_stack([gx.ravel(), gy.ravel()])
    grid_radii = np.full(25, R, dtype=float)

    # Additional circle placed in a square interstice hole
    # Hole center between four grid circles, e.g., around the bottom-left block
    hole_center = np.array([[0.2, 0.2]])
    hole_radius = R * (np.sqrt(2.0) - 1.0)  # tangent to four neighboring R-circles

    centers = np.vstack([grid_centers, hole_center])
    radii = np.concatenate([grid_radii, np.array([hole_radius], dtype=float)])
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