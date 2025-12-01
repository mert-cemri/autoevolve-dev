# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles (5x5 square grid + one central void circle)"""
import numpy as np

def construct_packing():
    """
    Place 25 equal circles (r=0.1) on a 5x5 square grid tangent to each other and the unit square.
    Add one extra circle in the central void tangent to its four neighbors with radius r*(sqrt(2)-1).
    This explicit construction yields a higher sum of radii than the 6-row hex layout.
    """
    r = 0.1
    xs = r + 2 * r * np.arange(5)
    ys = xs.copy()
    # 25 grid centers
    centers = np.array([(x, y) for y in ys for x in xs], dtype=float)
    # One extra circle in the central four-circle void
    centers = np.vstack([centers, [0.4, 0.4]])
    r_small = np.sqrt(2) * r - r  # tangent to four neighbors: d = sqrt(2)r, so r0 = d - r

    radii = np.append(np.full(25, r), r_small)
    return centers, radii, float(radii.sum())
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