# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles (5 hex rows + 3 boundary fillers)"""
import numpy as np

def construct_packing():
    # Base hex parameters: 5 rows with counts [5,4,5,4,5] at radius r≈0.1
    eps = 1e-9
    r = 0.1 - 1e-6
    s = 2 * r
    v = np.sqrt(3) * r

    centers = []
    radii = []

    # 23 base circles: rows j=0..4; even rows have 5, odd rows have 4
    for j in range(5):
        y = r + j * v
        if j % 2 == 0:
            xs = r + s * np.arange(5)  # 5 circles
        else:
            xs = 2 * r + s * np.arange(4)  # 4 circles
        for x in xs:
            centers.append([x, y])
            radii.append(r)

    # Extra 1: top cap centered above the middle gap of the top row, tangent to top boundary and two neighbors
    y_top = r + 4 * v
    dy0 = 1.0 - y_top
    r_top = (dy0 * dy0) / (2.0 * (dy0 + r)) - eps
    centers.append([6.0 * r, 1.0 - r_top])
    radii.append(r_top)

    # Side fillers: tangent to a side wall and to two adjacent base circles in rows j=2 and j=3
    # Closed-form for side radius Re = r * (9 - 6*sqrt(2))
    r_side = r * (9.0 - 6.0 * np.sqrt(2.0)) - eps
    y2 = r + 2 * v  # row j=2 (even)
    y_side = y2 + 2.0 * np.sqrt(r * r_side)

    # Extra 2: left wall filler
    centers.append([r_side, y_side])
    radii.append(r_side)

    # Extra 3: right wall filler
    centers.append([1.0 - r_side, y_side])
    radii.append(r_side)

    centers = np.array(centers, dtype=float)
    radii = np.array(radii, dtype=float)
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