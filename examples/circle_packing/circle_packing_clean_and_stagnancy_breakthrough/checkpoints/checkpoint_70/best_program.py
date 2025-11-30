# EVOLVE-BLOCK-START
import numpy as np
try:
    from scipy.optimize import linprog, minimize
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

def _seed_hex_65654(s=0.195):
    hv = s * (np.sqrt(3.0) / 2.0)
    rows = [6, 5, 6, 5, 4]
    y0 = 0.5 - 2.0 * hv
    xs = [0.0] * 5
    xs[2] = 0.5 - 0.5 * (rows[2] - 1) * s
    for k in (3, 4):
        xs[k] = xs[k - 1] + (s / 2.0 if rows[k] < rows[k - 1] else -s / 2.0)
    for k in (1, 0):
        xs[k] = xs[k + 1] + (s / 2.0 if rows[k] < rows[k + 1] else -s / 2.0)
    C = []
    for k, L in enumerate(rows):
        y = y0 + k * hv
        for i in range(L):
            C.append([xs[k] + i * s, y])
    return np.clip(np.array(C, float), 0.0, 1.0)

def _seed_hex_65654_shear(s=0.195, sh=0.03):
    C = _seed_hex_65654(s).copy()
    C[:,0] = np.clip(C[:,0] + sh * (C[:,1] - 0.5), 0.0, 1.0)
    return C

def _seed_hex_core_top():
    s3 = np.sqrt(3.0)
    r0 = 0.1
    dx, dy = 2.0 * r0, s3 * r0
    centers = []
    for k in range(5):
        y = r0 + k * dy
        xs = ([r0 + i * dx for i in range(5)] if k % 2 == 0
              else [2 * r0 + i * dx for i in range(4)])
        for x in xs:
            centers.append([x, y])
    C = 1.0 - (r0 + 4.0 * dy)
    re = max(0.0, (C * C) / (2.0 * (C + r0)) - 1e-4)
    y_top = 1.0 - re
    for x in [2 * r0, 4 * r0, 8 * r0]:
        centers.append([x, y_top])
    return np.clip(np.array(centers, float), 0.0, 1.0)

def _seed_hex_clip(n=26, spacing=0.188):
    s = float(spacing)
    h = (np.sqrt(3.0) / 2.0) * s
    m = s / 2.0
    centers, row, y = [], 0, m
    while y <= 1.0 - m + 1e-12 and len(centers) < n:
        off = 0.0 if (row % 2 == 0) else s / 2.0
        x = m + off
        while x <= 1.0 - m + 1e-12 and len(centers) < n:
            centers.append([x, y]); x += s
        row += 1; y += h
    while len(centers) < n:
        t = (len(centers) + 1) / (n + 1)
        centers.append([t, 0.5])
    return np.array(centers, float)

def _greedy_radii(centers, border=None):
    n = centers.shape[0]
    if border is None:
        x, y = centers[:, 0], centers[:, 1]
        border = np.minimum.reduce([x, y, 1 - x, 1 - y])
    r = np.array(border, float)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.hypot(*(centers[i] - centers[j])))
            s = r[i] + r[j]
            if s > d:
                if r[i] >= r[j]:
                    r[i] = max(0.0, d - r[j])
                else:
                    r[j] = max(0.0, d - r[i])
    return np.maximum(r, 0.0)

def _lp_radii_fixed_centers(centers):
    n = centers.shape[0]
    x, y = centers[:, 0], centers[:, 1]
    border = np.minimum.reduce([x, y, 1 - x, 1 - y])
    if not _HAVE_SCIPY:
        return _greedy_radii(centers, border)
    d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    rows, rhs = [], []
    for i in range(n):
        for j in range(i + 1, n):
            a = np.zeros(n); a[i] = 1.0; a[j] = 1.0
            rows.append(a); rhs.append(d[i, j])
    A_ub = np.array(rows, float) if rows else np.zeros((0, n), float)
    b_ub = np.array(rhs, float) if rhs else np.zeros((0,), float)
    c = -np.ones(n, float)
    bounds = [(0.0, float(b)) for b in border]
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        if res.success and res.x is not None:
            r = np.clip(np.asarray(res.x, float), 0.0, border)
            return r
    except Exception:
        pass
    return _greedy_radii(centers, border)

def _slsqp_optimize(centers, radii, maxiter=900, ftol=1e-10):
    if not _HAVE_SCIPY: return centers.copy(), radii.copy(), False
    n = centers.shape[0]
    z0 = np.zeros(3 * n, float)
    for i in range(n):
        z0[3 * i:3 * i + 2] = centers[i]
        z0[3 * i + 2] = max(0.0, min(float(radii[i]), 1.0))
    def obj(z): return -np.sum(z[2::3])
    def ineq(z):
        cons = []
        for i in range(n):
            xi, yi, ri = z[3*i], z[3*i+1], z[3*i+2]
            cons += [xi - ri, yi - ri, 1.0 - xi - ri, 1.0 - yi - ri]
        for i in range(n):
            xi, yi, ri = z[3*i], z[3*i+1], z[3*i+2]
            for j in range(i + 1, n):
                xj, yj, rj = z[3*j], z[3*j+1], z[3*j+2]
                dx, dy = xi - xj, yi - yj
                cons.append(dx*dx + dy*dy - (ri + rj)*(ri + rj))
        return np.array(cons, float)
    try:
        res = minimize(obj, z0, method='SLSQP',
                       bounds=[(0.0,1.0)]*(3*n),
                       constraints=[{'type':'ineq','fun':ineq}],
                       options={'maxiter':int(maxiter),'ftol':float(ftol),'disp':False})
        if not res.success or res.x is None: return centers.copy(), radii.copy(), False
        z = np.array(res.x, float)
        return z.reshape(n,3)[:,:2], z[2::3].copy(), True
    except Exception:
        return centers.copy(), radii.copy(), False

def _postprocess(centers, radii, eps=1e-9):
    C = np.clip(np.asarray(centers, float), 0.0, 1.0)
    x, y = C[:, 0], C[:, 1]
    R = np.maximum(np.asarray(radii, float), 0.0)
    border = np.minimum.reduce([x, y, 1 - x, 1 - y]) - eps
    R = np.minimum(R, border)
    n = len(R)
    for _ in range(16):
        changed = False
        for i in range(n):
            xi, yi = C[i]
            for j in range(i + 1, n):
                d = np.hypot(xi - C[j, 0], yi - C[j, 1])
                s = R[i] + R[j]
                if s > d - eps:
                    if R[i] >= R[j]:
                        ni = max(0.0, d - eps - R[j])
                        if ni < R[i] - 1e-15: R[i] = ni; changed = True
                    else:
                        nj = max(0.0, d - eps - R[i])
                        if nj < R[j] - 1e-15: R[j] = nj; changed = True
        if not changed: break
    R = np.minimum(R, np.minimum.reduce([x, y, 1 - x, 1 - y]) - eps)
    return C, np.maximum(R, 0.0)

def construct_packing():
    seeds = []
    for s in (0.195, 0.19, 0.187):
        seeds.append(_seed_hex_65654(s))
        seeds.append(_seed_hex_65654_shear(s, sh=0.03))
    seeds.append(_seed_hex_core_top())
    seeds.append(_seed_hex_clip(26, spacing=0.192))
    seeds.append(_seed_hex_clip(26, spacing=0.188))

    best = None; best_sum = -1.0
    for c0 in seeds:
        r0 = _lp_radii_fixed_centers(c0)
        c1, r1 = _postprocess(c0, r0)
        s1 = float(np.sum(r1))
        c_opt, r_opt, ok = _slsqp_optimize(c1, r1, maxiter=900, ftol=1e-10)
        c2, r2 = _postprocess(c_opt, r_opt)
        s2 = float(np.sum(r2))
        if s2 > best_sum + 1e-12: best, best_sum = (c2, r2), s2
        if s1 > best_sum + 1e-12: best, best_sum = (c1, r1), s1
    centers, radii = best
    return centers, radii, float(best_sum)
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