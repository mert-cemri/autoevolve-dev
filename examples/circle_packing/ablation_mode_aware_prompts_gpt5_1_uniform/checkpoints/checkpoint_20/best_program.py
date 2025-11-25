# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""
import numpy as np

def construct_packing():
    # 25-point square lattice (spacing=0.2, baseline radius r0=0.1)
    r0 = 0.1
    xs = r0 + 2 * r0 * np.arange(5)
    grid = np.array([[x, y] for y in xs for x in xs], dtype=float)  # 25 centers

    # Add a 26th center at the center of a lattice cell (a "hole")
    extra = np.array([[2 * r0, 2 * r0]], dtype=float)  # (0.2, 0.2)
    centers = np.vstack([grid, extra])

    # Radii: all grid circles at r0; extra radius limited by neighbors and borders
    radii = np.full(26, r0, dtype=float)
    x, y = centers[-1]
    border = min(x, y, 1 - x, 1 - y)
    d = np.linalg.norm(grid - centers[-1], axis=1)
    # To avoid overlap: r_extra <= min_j (d_j - r0), plus border cap
    r_extra = max(0.0, min(border, np.min(d - r0)) - 1e-12)
    radii[-1] = r_extra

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