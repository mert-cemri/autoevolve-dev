# EVOLVE-BLOCK-START
import numpy as np


def circle_packing21() -> np.ndarray:
    """
    Places 21 non-overlapping circles inside a rectangle of perimeter 4 in order to maximize the sum of their radii.

    Strategy:
      - Use a hexagonal packing pattern with 5 rows containing [5,4,5,4,3] circles.
      - Choose the rectangle width/height (W,H) to balance horizontal and vertical constraints for equal radii.
        For equal radius r, constraints are: W >= 10r (rows with 5) and H >= (2 + 4*sqrt(3)) r (5 rows).
        With W + H = 2, the optimal r occurs when both are tight simultaneously.

    Returns:
        circles: np.array of shape (21,3), rows are (x,y,r).
    """
    sqrt3 = np.sqrt(3.0)
    s = 2.0 + 4.0 * sqrt3
    r = 2.0 / (10.0 + s)  # maximize r with W=10r and H=sr while W+H=2
    # W = 10*r; H = s*r  # implied; circles are placed in [0,W]x[0,H]

    rows = [5, 4, 5, 4, 3]
    circles = []
    for i, k in enumerate(rows):
        y = r + i * sqrt3 * r
        if k == 5:
            xs = [r + 2 * r * j for j in range(5)]
        elif k == 4:
            xs = [2 * r + 2 * r * j for j in range(4)]
        else:  # k == 3
            xs = [3 * r, 5 * r, 7 * r]
        for x in xs:
            circles.append([x, y, r])

    return np.array(circles, dtype=float)


# EVOLVE-BLOCK-END

if __name__ == "__main__":
    circles = circle_packing21()
    print(f"Radii sum: {np.sum(circles[:,-1])}")
