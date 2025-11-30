# EVOLVE-BLOCK-START
import numpy as np

# ---------- Explicit constructors (deterministic) ----------
def _sheared_hex(counts, sx=0.19, shear=0.0, yscale=1.0):
    mmax = max(counts); sy = (np.sqrt(3.0) / 2.0) * sx
    rows = len(counts); y0 = 0.5 - 0.5 * (rows - 1) * sy
    cs = []
    for k, m in enumerate(counts):
        y = y0 + k * sy
        w = (m - 1) * sx if m > 1 else 0.0
        x0 = 0.5 - 0.5 * w
        if m < mmax: x0 += 0.5 * sx
        if (k % 2) == 1: x0 += 0.25 * sx
        xs = [0.5] if m <= 1 else [x0 + j * sx for j in range(m)]
        for x in xs:
            yy = 0.5 + yscale * (y - 0.5)
            xx = x + shear * (yy - 0.5)
            cs.append([xx, yy])
    return np.clip(np.array(cs, float), 0.0, 1.0)

def _corners_plus_hex(c=0.074, sx=0.196, xpad=0.13, ypad=0.13, yscale=0.968):
    C = [[c, c], [1 - c, c], [c, 1 - c], [1 - c, 1 - c]]
    counts = [4, 5, 4, 5, 4]
    sy = (np.sqrt(3.0) / 2.0) * sx
    rows = len(counts); y0 = 0.5 - 0.5 * (rows - 1) * sy; mmax = max(counts)
    for k, m in enumerate(counts):
        y = y0 + k * sy; y = 0.5 + yscale * (y - 0.5)
        if m <= 1:
            xs = [0.5]
        else:
            w = (m - 1) * sx; x0 = 0.5 - 0.5 * w
            if m < mmax: x0 += 0.5 * sx
            if (k % 2) == 1: x0 += 0.22 * sx
            xs = [x0 + j * sx for j in range(m)]
        for x in xs: C.append([x, y])
    C = np.array(C, float)
    C[:, 0] = np.clip(C[:, 0], xpad, 1 - xpad)
    C[:, 1] = np.clip(C[:, 1], ypad, 1 - ypad)
    return np.clip(C, 0.0, 1.0)

def _edges_plus_hex(e=0.088, sx=0.19, yscale=0.97):
    C = [[0.5, e], [0.5, 1 - e], [e, 0.5], [1 - e, 0.5]]
    counts = [5, 6, 5, 6]
    sy = (np.sqrt(3.0) / 2.0) * sx
    rows = len(counts); y0 = 0.5 - 0.5 * (rows - 1) * sy; mmax = max(counts)
    for k, m in enumerate(counts):
        y = y0 + k * sy; y = 0.5 + yscale * (y - 0.5)
        if m <= 1:
            xs = [0.5]
        else:
            w = (m - 1) * sx; x0 = 0.5 - 0.5 * w
            if m < mmax: x0 += 0.5 * sx
            if (k % 2) == 1: x0 += 0.25 * sx
            xs = [x0 + j * sx for j in range(m)]
        for x in xs: C.append([x, y])
    return np.clip(np.array(C, float), 0.0, 1.0)

def _corners_edges_hex(c=0.074, e=0.086, sx=0.192, yscale=0.968):
    # 4 corners + 8 edge fillers (2 per side) + 4-row interior [3,4,4,3] = 26
    C = [[c, c], [1 - c, c], [c, 1 - c], [1 - c, 1 - c],
         [0.25, e], [0.75, e], [0.25, 1 - e], [0.75, 1 - e],
         [e, 0.25], [e, 0.75], [1 - e, 0.25], [1 - e, 0.75]]
    counts = [3, 4, 4, 3]
    sy = (np.sqrt(3.0) / 2.0) * sx
    rows = len(counts); y0 = 0.5 - 0.5 * (rows - 1) * sy; mmax = max(counts)
    xpad = max(c, e) + 0.25 * sx; ypad = max(c, e) + 0.25 * sx
    for k, m in enumerate(counts):
        y = y0 + k * sy; y = 0.5 + yscale * (y - 0.5)
        if m <= 1:
            xs = [0.5]
        else:
            w = (m - 1) * sx; x0 = 0.5 - 0.5 * w
            if m < mmax: x0 += 0.5 * sx
            if (k % 2) == 1: x0 += 0.22 * sx
            xs = [x0 + j * sx for j in range(m)]
        for x in xs: C.append([x, y])
    C = np.array(C, float)
    C[:, 0] = np.clip(C[:, 0], xpad, 1 - xpad)
    C[:, 1] = np.clip(C[:, 1], ypad, 1 - ypad)
    return np.clip(C, 0.0, 1.0)

def _hex_clip(n=26, s=0.19):
    h = (np.sqrt(3.0) / 2.0) * s; m = s / 2.0
    C = []; y = m; row = 0
    while y <= 1 - m + 1e-12 and len(C) < n:
        x = m + (0.0 if row % 2 == 0 else s / 2.0)
        while x <= 1 - m + 1e-12 and len(C) < n:
            C.append([x, y]); x += s
        row += 1; y += h
    while len(C) < n:
        t = (len(C) + 1) / (n + 1); C.append([t, 0.5])
    return np.array(C, float)

def _seed_bank():
    return [
        _sheared_hex([6, 6, 6, 5, 3], sx=0.182, shear= 0.030, yscale=0.966),
        _sheared_hex([6, 5, 6, 5, 4], sx=0.195, shear=-0.028, yscale=0.970),
        _sheared_hex([5, 6, 5, 6, 4], sx=0.194, shear= 0.026, yscale=0.972),
        _sheared_hex([6, 6, 5, 5, 4], sx=0.191, shear=-0.020, yscale=0.968),
        _sheared_hex([4, 5, 4, 5, 4, 4], sx=0.183, shear=0.022, yscale=0.965),
        _sheared_hex([4, 5, 5, 4, 4, 4], sx=0.182, shear=-0.024, yscale=0.966),
        _corners_plus_hex(c=0.074, sx=0.196, xpad=0.13, ypad=0.13, yscale=0.968),
        _edges_plus_hex(e=0.088, sx=0.19, yscale=0.97),
        _corners_edges_hex(c=0.074, e=0.086, sx=0.192, yscale=0.968),
        _hex_clip(26, 0.19),
        _hex_clip(26, 0.186),
    ]

# ---------- Radii by LP at fixed centers ----------
def _lp_radii(C):
    n = C.shape[0]; x, y = C[:, 0], C[:, 1]
    B = np.minimum.reduce([x, y, 1 - x, 1 - y])
    try:
        from scipy.optimize import linprog
        c = -np.ones(n, float); A = []; b = []
        A.extend(np.eye(n)); b.extend(B.tolist())
        for i in range(n):
            for j in range(i + 1, n):
                row = np.zeros(n, float); row[i] = 1.0; row[j] = 1.0
                A.append(row); b.append(np.linalg.norm(C[i] - C[j]))
        res = linprog(c, A_ub=np.array(A, float), b_ub=np.array(b, float),
                      bounds=[(0.0, None)] * n, method="highs")
        if getattr(res, "success", False) and res.x is not None:
            r = np.minimum(B, np.maximum(0.0, res.x))
            return r.astype(float)
    except Exception:
        pass
    r = B.copy()
    for _ in range(4):
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(C[i] - C[j]); s = r[i] + r[j]
                if s > d:
                    e = 0.5 * (s - d)
                    r[i] = max(0.0, r[i] - e); r[j] = max(0.0, r[j] - e)
        r = np.minimum(r, B)
    return r

# ---------- Joint optimization (optional refinement) ----------
def _slsqp_optimize(C0, R0, it=1600, ftol=1e-10):
    try:
        from scipy.optimize import minimize
    except Exception:
        return C0.copy(), R0.copy(), False
    n = len(R0); z0 = np.zeros(3 * n, float)
    for i in range(n):
        z0[3*i:3*i+2] = C0[i]; z0[3*i+2] = float(np.clip(R0[i], 0.0, 1.0))
    def f(z): return -np.sum(z[2::3])
    def g(z):
        cons = []
        for i in range(n):
            xi, yi, ri = z[3*i:3*i+3]
            cons += [xi - ri, yi - ri, 1.0 - xi - ri, 1.0 - yi - ri]
        for i in range(n):
            xi, yi, ri = z[3*i:3*i+3]
            for j in range(i + 1, n):
                xj, yj, rj = z[3*j:3*j+3]
                dx, dy = xi - xj, yi - yj
                cons.append(dx*dx + dy*dy - (ri + rj)**2)
        return np.array(cons, float)
    res = minimize(f, z0, method="SLSQP",
                   bounds=[(0.0, 1.0)] * (3 * n),
                   constraints=[{'type': 'ineq', 'fun': g}],
                   options={'maxiter': int(it), 'ftol': float(ftol), 'disp': False})
    z = getattr(res, "x", z0)
    C = np.vstack([z[3*i:3*i+2] for i in range(n)]); R = z[2::3].copy()
    return C, R, bool(getattr(res, "success", False))

# ---------- Feasibility repair ----------
def _repair(C, R, it=6, tol=1e-9):
    C = np.clip(C, 0.0, 1.0)
    for _ in range(it):
        x, y = C[:, 0], C[:, 1]
        B = np.minimum.reduce([x, y, 1 - x, 1 - y])
        R = np.minimum(np.maximum(R, 0.0), B)
        ch = False
        for i in range(len(R)):
            for j in range(i + 1, len(R)):
                d = np.linalg.norm(C[i] - C[j])
                if R[i] + R[j] > d + tol:
                    e = 0.5 * (R[i] + R[j] - d)
                    ni, nj = max(0.0, R[i] - e), max(0.0, R[j] - e)
                    if ni < R[i] or nj < R[j]:
                        R[i], R[j] = ni, nj; ch = True
        if not ch: break
    x, y = C[:, 0], C[:, 1]
    B = np.minimum.reduce([x, y, 1 - x, 1 - y])
    R = np.minimum(np.maximum(R, 0.0), B)
    return C, R

# ---------- Main constructor ----------
def construct_packing():
    seeds = [C for C in _seed_bank() if C.shape[0] == 26]
    evals = []
    for C0 in seeds:
        R0 = _lp_radii(C0)
        Cb, Rb = _repair(C0, R0, it=5)
        evals.append((float(np.sum(Rb)), Cb, Rb))
    evals.sort(key=lambda t: t[0], reverse=True)
    topk = evals[:6]
    best_S, best_C, best_R = topk[0]

    for Sb, Cb, Rb in topk:
        C1, R1, _ = _slsqp_optimize(Cb, Rb, it=1800, ftol=8e-11)
        R1 = _lp_radii(C1); C1, R1 = _repair(C1, R1, it=7)
        S1 = float(np.sum(R1))
        if S1 > best_S + 1e-12: best_S, best_C, best_R = S1, C1, R1

        C2, R2, _ = _slsqp_optimize(C1, R1, it=900, ftol=6e-11)
        R2 = _lp_radii(C2); C2, R2 = _repair(C2, R2, it=7)
        S2 = float(np.sum(R2))
        if S2 > best_S + 1e-12: best_S, best_C, best_R = S2, C2, R2

    return best_C.astype(float), best_R.astype(float), float(best_S)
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
    # visualize(centers, radii)