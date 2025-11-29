# EVOLVE-BLOCK-START
"""
Deterministic explicit constructor for n=26 circle packing in the unit square.

Improvements over prior attempts:
 - Sharper initial radii: r0 = min(border, 0.5*nearest_neighbor).
 - Focused deterministic parameter grid tuned for near-hex/tapered rows.
 - Small deterministic local center tweaks (8 directions) that accept only improvements.
 - Robust vectorized shrink/expand relaxation to compute maximal radii for fixed centers.
 - Compact, readable implementation.
"""
import numpy as np

def construct_packing():
    n = 26
    # A compact set of promising row-count patterns summing to 26
    patterns = [
        [4,6,6,6,4],  # wide core
        [5,6,5,5,5],  # tapered
        [5,6,6,4,5],  # asymmetric
    ]

    # Focused deterministic parameter grid (kept small but effective)
    margins   = [0.010, 0.014, 0.018]
    hx_scales = [0.98, 1.00, 1.03]
    vy_scales = [0.96, 1.00]
    staggers  = [0.45, 0.50]
    edge_pulls = [0.0, 0.06]     # fraction of vy to pull outer rows inward
    side_pulls = [0.0, 0.06]     # endpoint inward pull (fraction of hx)
    lateral_shifts = [-0.012, 0.0, 0.012]

    best_sum = -1.0
    bestC = None
    bestR = None

    for rows in patterns:
        if sum(rows) != n:
            continue
        for m in margins:
            for hx_s in hx_scales:
                for vy_s in vy_scales:
                    for st in staggers:
                        for ep in edge_pulls:
                            for sp in side_pulls:
                                for lat in lateral_shifts:
                                    C = build_centers(rows, m, hx_s, vy_s, st, ep, sp, lat)
                                    R = compute_max_radii(C)
                                    s = float(R.sum())
                                    # short local tweak to climb small plateaus
                                    C2, R2, s2 = local_tweak(C.copy(), R.copy(), tries=48)
                                    if s2 > s:
                                        C, R, s = C2, R2, s2
                                    if s > best_sum + 1e-14:
                                        best_sum, bestC, bestR = s, C.copy(), R.copy()

    # fallback (unlikely)
    if bestC is None:
        rows = [5,6,5,5,5]
        bestC = build_centers(rows, 0.014, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0)
        bestR = compute_max_radii(bestC)
        best_sum = float(bestR.sum())

    return bestC, bestR, float(best_sum)

def build_centers(rows, margin, hx_scale, vy_scale, stagger_frac, edge_pull, side_pull, lateral_shift):
    # horizontal step from widest row
    max_cols = max(rows)
    if max_cols <= 1:
        hx = 1.0 - 2.0*margin
    else:
        hx = (1.0 - 2.0*margin) / (max_cols - 1)
    hx *= hx_scale
    vy = (np.sqrt(3.0)/2.0) * hx * vy_scale

    nrows = len(rows)
    total_h = vy * (nrows - 1) if nrows > 1 else 0.0
    y0 = 0.5 - total_h/2.0
    mid = (nrows - 1)/2.0 if nrows > 1 else 0.0

    centers = []
    for ri, cnt in enumerate(rows):
        t = 0.0 if nrows <= 1 else (ri - mid) / max(1e-12, mid)  # in [-1,1]
        y = y0 + ri*vy - edge_pull * vy * t  # pull outer rows slightly inward
        if cnt == 1:
            x_start = 0.5
            row_w = 0.0
        else:
            row_w = hx * (cnt - 1)
            x_start = 0.5 - row_w/2.0
        if ri % 2 == 1:
            x_start += stagger_frac * hx
        x_start += lateral_shift
        # clamp to margins
        x_start = np.clip(x_start, margin, 1.0 - margin - row_w)
        for j in range(cnt):
            x = x_start + j*hx
            if j == 0:
                x += side_pull * hx
            elif j == cnt-1:
                x -= side_pull * hx
            centers.append([min(max(x,1e-8),1.0-1e-8), min(max(y,1e-8),1.0-1e-8)])
    C = np.array(centers, dtype=float)

    # ensure exactly 26 centers deterministically
    if C.shape[0] > 26:
        C = C[:26].copy()
    elif C.shape[0] < 26:
        k = 26 - C.shape[0]
        base = np.array([0.5, 0.5])
        for i in range(k):
            off = ( (i // 4) + 1 ) * 6e-4
            ang = (i * 2.0 * np.pi / max(1, k))
            pt = base + off * np.array([np.cos(ang), np.sin(ang)])
            C = np.vstack([C, np.clip(pt, 1e-8, 1.0 - 1e-8)])
    return C

def compute_max_radii(C, max_iters=1000, tol=1e-12):
    # Vectorized monotone shrink/expand relaxation with strong initialization
    n = C.shape[0]
    if n == 0:
        return np.array([])
    xs = C[:,0]; ys = C[:,1]
    border = np.minimum(np.minimum(xs, 1.0 - xs), np.minimum(ys, 1.0 - ys))
    border = np.maximum(border, 0.0)

    diff = C[:,None,:] - C[None,:,:]
    D = np.sqrt(np.maximum(0.0, np.sum(diff*diff, axis=2)))
    np.fill_diagonal(D, np.inf)

    nearest = D.min(axis=1)
    r = np.minimum(border, 0.5 * nearest)  # improved start

    for _ in range(max_iters):
        changed = False
        # shrink pass: detect overlapping pairs and reduce the larger of each pair
        S = r[:,None] + r[None,:]
        over = np.triu(S > D + tol, k=1)
        if over.any():
            idxs = np.transpose(np.nonzero(over))
            # sort pairs by overlap amount descending for faster resolution
            overlaps = (r[idxs[:,0]] + r[idxs[:,1]] - D[idxs[:,0], idxs[:,1]])
            order = np.argsort(-overlaps)
            for k in order:
                i, j = idxs[k]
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
        # expand pass: each circle grows to min(border, min_j (D_ij - r_j))
        allowed_pairs = D - r[None,:]
        allowed = np.minimum(border, allowed_pairs.min(axis=1))
        allowed = np.maximum(allowed, 0.0)
        grow = allowed - r
        if np.any(grow > tol):
            r[grow > tol] = allowed[grow > tol]
            changed = True
        if not changed:
            break

    # final feasibility clamp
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

def local_tweak(C, r, tries=48):
    # Deterministic small center nudges that accept only improvements
    bestC = C.copy(); bestr = r.copy(); bests = float(r.sum())
    n = C.shape[0]
    if n == 0:
        return bestC, bestr, bests
    # try cycling through circles deterministically
    for t in range(tries):
        i = t % n
        delta = max(4e-4, min(0.012, 0.18 * (bestr[i] if bestr[i] > 0 else 0.01)))
        dirs = np.array([[delta,0],[-delta,0],[0,delta],[0,-delta],[delta/1.4142,delta/1.4142],[-delta/1.4142,delta/1.4142],[delta/1.4142,-delta/1.4142],[-delta/1.4142,-delta/1.4142]])
        improved = False
        for off in dirs:
            Ctry = bestC.copy()
            Ctry[i] = np.clip(Ctry[i] + off, 1e-8, 1.0 - 1e-8)
            rtry = compute_max_radii(Ctry, max_iters=300)
            s = float(rtry.sum())
            if s > bests + 1e-12:
                bestC, bestr, bests = Ctry, rtry, s
                improved = True
                break
        if improved:
            # restart scanning to propagate benefits
            continue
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

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for (x,y), rr in zip(centers, radii):
        ax.add_patch(Circle((x,y), rr, alpha=0.6, edgecolor='k'))
    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()

if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii:.6f}")
    # To inspect arrangement:
    # visualize(centers, radii)