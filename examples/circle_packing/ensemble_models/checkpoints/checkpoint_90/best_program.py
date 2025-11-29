# EVOLVE-BLOCK-START
"""
Deterministic explicit constructor for n=26 circle packing in the unit square.

Strategy:
 - Build a small collection of hand-tuned near-hex/tapered row patterns that sum to 26.
 - Sweep a modest deterministic parameter grid (margin, horizontal scale, vertical scale,
   stagger fraction and small lateral shift) to produce candidate center sets.
 - For each candidate compute maximal feasible radii with a robust greedy shrink/expand
   relaxation (vectorized where possible).
 - Apply a short deterministic local center tweak pass (try few small displacements)
   that accepts only improvements in the sum of radii.
 - Return the best arrangement found.
"""
import numpy as np

def construct_packing():
    n = 26
    # hand-picked row patterns summing to 26 (different symmetries / tapering)
    patterns = [
        [5,6,5,5,5],
        [6,5,6,5,4],
        [5,6,4,6,5],
        [4,6,6,6,4],
        [5,5,6,5,5],
        [6,6,5,4,5],
        [5,6,6,4,5],
    ]

    margins = [0.012, 0.016, 0.02]
    hx_scales = [0.94, 0.98, 1.02]
    vy_scales = [0.96, 1.0, 1.04]
    staggers = [0.0, 0.5]
    lateral = [-0.01, 0.0, 0.01]  # small horizontal shift of entire layout

    best_sum = -1.0
    best_centers = None
    best_radii = None

    for rows in patterns:
        if sum(rows) != n:
            continue
        for m in margins:
            for hx_s in hx_scales:
                for vy_s in vy_scales:
                    for st in staggers:
                        for shift in lateral:
                            C = build_centers_from_rows(rows, m, hx_s, vy_s, st, shift)
                            if C.shape[0] != n:
                                continue
                            r = compute_max_radii(C)
                            s = float(r.sum())
                            # local deterministic tweak to escape small local traps
                            C2, r2, s2 = local_center_tweak(C.copy(), r.copy(), tries=64)
                            if s2 > s:
                                C, r, s = C2, r2, s2
                            if s > best_sum:
                                best_sum = s
                                best_centers = C.copy()
                                best_radii = r.copy()

    # fallback simple centered pattern
    if best_centers is None:
        rows = [5,6,5,5,5]
        best_centers = build_centers_from_rows(rows, 0.016, 1.0, 1.0, 0.5, 0.0)
        best_radii = compute_max_radii(best_centers)
        best_sum = float(best_radii.sum())

    return best_centers, best_radii, float(best_sum)

def build_centers_from_rows(rows, margin, hx_scale, vy_scale, stagger_frac, lateral_shift):
    # compute horizontal step based on widest row and margin, then apply scales
    max_cols = max(rows)
    if max_cols <= 1:
        hx = 1.0 - 2.0 * margin
    else:
        hx = (1.0 - 2.0 * margin) / (max_cols - 1)
    hx *= hx_scale
    vy = (np.sqrt(3.0) / 2.0) * hx * vy_scale

    nrows = len(rows)
    total_h = vy * (nrows - 1) if nrows > 1 else 0.0
    y0 = 0.5 - total_h / 2.0

    centers = []
    for ri, cnt in enumerate(rows):
        y = y0 + ri * vy
        if cnt == 1:
            x_start = 0.5
        else:
            row_w = hx * (cnt - 1)
            x_start = 0.5 - row_w / 2.0
        # stagger odd rows by fraction of hx
        if ri % 2 == 1:
            x_start += stagger_frac * hx
        x_start += lateral_shift  # small global lateral tweak
        for j in range(cnt):
            x = x_start + j * hx
            centers.append([x, y])

    centers = np.array(centers, dtype=float)
    # clip to safe interior and trim/pad deterministically if needed
    centers = np.clip(centers, 1e-8, 1.0 - 1e-8)
    if centers.shape[0] > 26:
        centers = centers[:26].copy()
    elif centers.shape[0] < 26:
        # pad evenly on a small circle around center
        k = 26 - centers.shape[0]
        base = np.array([0.5, 0.5])
        for i in range(k):
            off = ( (i // 4) + 1 ) * 6e-4
            ang = (i * 2.0 * np.pi / max(1, k))
            pt = base + off * np.array([np.cos(ang), np.sin(ang)])
            centers = np.vstack([centers, np.clip(pt, 1e-8, 1.0 - 1e-8)])
    return centers

def compute_max_radii(centers, max_iters=800, tol=1e-10):
    # vectorized greedy shrink/expand relaxation
    n = centers.shape[0]
    xs = centers[:,0]; ys = centers[:,1]
    border = np.minimum(np.minimum(xs, 1.0 - xs), np.minimum(ys, 1.0 - ys))
    border = np.maximum(border, 0.0)
    # pairwise distances
    diff = centers[:,None,:] - centers[None,:,:]
    D = np.sqrt(np.maximum(0.0, np.sum(diff**2, axis=2)))
    np.fill_diagonal(D, np.inf)
    r = border.copy()

    for _ in range(max_iters):
        changed = False
        # shrink pass: for pairs where sums exceed distance, reduce larger
        S = r[:,None] + r[None,:]  # matrix of sums
        over = S > D + tol
        if over.any():
            # iterate over pairs (i<j) only
            idxs = np.transpose(np.nonzero(np.triu(over, k=1)))
            for i,j in idxs:
                dij = D[i,j]
                if r[i] + r[j] > dij + tol:
                    if r[i] >= r[j]:
                        newi = max(0.0, dij - r[j])
                        if newi < r[i] - tol:
                            r[i] = newi; changed = True
                    else:
                        newj = max(0.0, dij - r[i])
                        if newj < r[j] - tol:
                            r[j] = newj; changed = True
        # expand pass: each circle can grow to min(border, min_j D_ij - r_j)
        allowed_pairs = D - r[None,:]
        allowed = np.minimum(border, allowed_pairs.min(axis=1))
        allowed = np.maximum(allowed, 0.0)
        grow = allowed - r
        if np.any(grow > tol):
            r[grow > tol] = allowed[grow > tol]
            changed = True
        if not changed:
            break

    # final feasibility clamp (pairwise and border)
    r = np.minimum(r, border)
    for i in range(n):
        for j in range(i+1, n):
            dij = D[i,j]
            if r[i] + r[j] > dij:
                if r[i] >= r[j]:
                    r[i] = max(0.0, dij - r[j])
                else:
                    r[j] = max(0.0, dij - r[i])
    return np.maximum(r, 0.0)

def local_center_tweak(C, r, tries=64):
    # deterministic small local displacement attempts that accept improvements
    bestC = C.copy(); bestr = r.copy(); bests = float(r.sum())
    n = C.shape[0]
    # precompute D for current centers
    for t in range(tries):
        i = t % n  # cycle through indices deterministically
        # displacement radius proportional to current radius but clipped
        delta = max(6e-4, min(0.012, 0.18 * (bestr[i] if bestr[i] > 0 else 0.01)))
        # try 4 directions (E,N,W,S)
        cand_offsets = np.array([[delta,0],[0,delta],[-delta,0],[0,-delta]])
        improved = False
        for off in cand_offsets:
            Ctry = bestC.copy()
            Ctry[i] = np.clip(Ctry[i] + off, 1e-8, 1.0 - 1e-8)
            rtry = compute_max_radii(Ctry, max_iters=200)
            s = float(rtry.sum())
            if s > bests + 1e-12:
                bestC, bestr, bests = Ctry, rtry, s
                improved = True
                break
        if not improved:
            # also try tiny diagonal moves deterministically
            off = np.array([delta/1.4142, delta/1.4142])
            Ctry = bestC.copy()
            Ctry[i] = np.clip(Ctry[i] + off, 1e-8, 1.0 - 1e-8)
            rtry = compute_max_radii(Ctry, max_iters=200)
            s = float(rtry.sum())
            if s > bests + 1e-12:
                bestC, bestr, bests = Ctry, rtry, s
    return bestC, bestr, bests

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
        circle = Circle(center, radius, alpha=0.6, edgecolor='k')
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center", fontsize=8)

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()

if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # To inspect arrangement:
    # visualize(centers, radii)