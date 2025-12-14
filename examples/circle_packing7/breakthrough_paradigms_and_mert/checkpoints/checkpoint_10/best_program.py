# EVOLVE-BLOCK-START
"""Constructor-based explicit circle packing for n=26 circles in a unit square."""
import numpy as np

def construct_packing():
    """
    Construct a specific arrangement of 26 circles in a unit square using a hexagonal
    backbone of 23 equal circles (radius 0.1) plus 3 larger gap circles tangent to
    the top border and adjacent top-row circles.

    Returns:
        centers: np.ndarray (26, 2)
        radii: np.ndarray (26,)
        sum_radii: float
    """
    R = 0.1
    h = np.sqrt(3.0) * R

    centers = []
    radii = []

    # 5 hex rows: counts 5,4,5,4,5 with radius R
    for k in range(5):
        y = R + k * h
        if k % 2 == 0:
            xs = R + 2 * R * np.arange(5)  # 0.1, 0.3, 0.5, 0.7, 0.9
        else:
            xs = 2 * R + 2 * R * np.arange(4)  # 0.2, 0.4, 0.6, 0.8
        for x in xs:
            centers.append((float(x), float(y)))
            radii.append(R)

    # 3 top-gap circles tangent to: top border and two adjacent top-row circles.
    # Geometry: for top row at y4 and adjacent centers at x=a,b with |a-b|=2R,
    # the midpoint x=(a+b)/2, and radius s = d^2 / (2(d+R)) with d = 1 - y4.
    y4 = R + 4 * h
    d = 1.0 - y4
    s = d * d / (2.0 * (d + R))
    eps = 1e-9
    s = max(0.0, s - eps)  # tiny safety margin

    for xm in (0.2, 0.4, 0.6):
        centers.append((xm, 1.0 - s))
        radii.append(s)

    centers = np.array(centers, dtype=float)
    radii = np.array(radii, dtype=float)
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
    print(f"Sum of radii: {sum_radii:.6f}")
    # AlphaEvolve improved this to 2.635

    # Uncomment to visualize:
    # visualize(centers, radii)