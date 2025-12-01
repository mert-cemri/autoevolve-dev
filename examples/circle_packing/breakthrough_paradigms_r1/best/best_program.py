# EVOLVE-BLOCK-START
import numpy as np

def construct_packing():
    """
    Deterministic constructor for 26 circles in a unit square.
    - Build a diverse set of explicit hex/grid-inspired seeds.
    - For each seed, compute the exact optimal radii for fixed centers via LP (HiGHS) if available;
      otherwise fall back to a robust feasibility projector.
    - If SciPy's SLSQP is available, briefly refine centers+radii under exact constraints; then
      recompute optimal radii via LP for the refined centers.
    - Return the best scoring configuration.
    """
    seeds = generate_seeds()
    best = None

    # Evaluate all seeds with LP/fallback
    for C in seeds:
        r = compute_max_radii(C)
        s = float(r.sum())
        if (best is None) or (s > best[2]):
            best = (C.copy(), r.copy(), s)

    # Optional SLSQP refinement of centers + radii
    try:
        from scipy.optimize import minimize

        def pack_z(c, r):
            return np.concatenate([c.ravel(), r])

        def unpack_z(z, n):
            c = z[: 2 * n].reshape(n, 2)
            r = z[2 * n :]
            return c, r

        def obj(z, n):
            return -float(np.sum(z[2 * n :]))

        def obj_jac(z, n):
            g = np.zeros_like(z)
            g[2 * n :] = -1.0
            return g

        def make_constraints(n):
            I, J = np.triu_indices(n, k=1)

            def cons_border(z):
                c = z[: 2 * n].reshape(n, 2)
                r = z[2 * n :]
                x = c[:, 0]; y = c[:, 1]
                return np.concatenate([x - r, 1.0 - x - r, y - r, 1.0 - y - r])

            def cons_pairs(z):
                c = z[: 2 * n].reshape(n, 2)
                r = z[2 * n :]
                dij = np.linalg.norm(c[I] - c[J], axis=1)
                return dij - (r[I] + r[J])

            return [
                {"type": "ineq", "fun": cons_border},
                {"type": "ineq", "fun": cons_pairs},
            ]

        refined = None
        for C in seeds:
            n = C.shape[0]
            r0 = compute_max_radii(C)
            z0 = pack_z(C, r0)
            bounds = [(0.0, 1.0)] * (2 * n) + [(0.0, 1.0)] * n
            res = minimize(
                fun=lambda z: obj(z, n),
                x0=z0,
                method="SLSQP",
                jac=lambda z: obj_jac(z, n),
                bounds=bounds,
                constraints=make_constraints(n),
                options={"maxiter": 1200, "ftol": 1e-12, "disp": False},
            )
            if res.success and np.isfinite(res.fun):
                Ccand, _ = unpack_z(res.x, n)
            else:
                Ccand = C.copy()

            # Crucial: recompute radii via exact LP for refined centers
            rcand = compute_max_radii(Ccand)
            s = float(np.sum(rcand))
            if (refined is None) or (s > refined[2]):
                refined = (Ccand.copy(), rcand.copy(), s)

        if refined is not None and refined[2] >= best[2]:
            best = refined
    except Exception:
        pass

    return best[0], best[1], best[2]


def generate_seeds():
    """
    Deterministic center layouts combining grid, biased grid, rotation, and compact hex rows.
    Returns a list of (26,2) arrays.
    """
    seeds = []
    # Base 5x5 grid with spacing 0.2 and one interstitial at (0.6,0.6)
    R = 0.10
    xs = R + 2 * R * np.arange(5)
    base25 = np.array([[x, y] for y in xs for x in xs], dtype=float)
    inter1 = np.array([[xs[2] + R, xs[2] + R]])
    inter2 = np.array([[xs[2] + R, xs[2] - R]])

    # Seed A: base grid + (0.6,0.6)
    seeds.append(np.vstack([base25, inter1]))

    # Seed B: base grid + (0.6,0.4)
    seeds.append(np.vstack([base25, inter2]))

    # Seed C: outward-biased grid (expand outer rows/cols), + (0.6,0.6)
    C = base25.copy()
    shift = np.array([-0.035, -0.015, 0.0, 0.015, 0.035])
    for k in range(25):
        i = k % 5; j = k // 5
        C[k, 0] += shift[i]
        C[k, 1] += shift[j]
    C = np.clip(C, 1e-6, 1 - 1e-6)
    seeds.append(np.vstack([C, inter1]))

    # Seed D: small deterministic jitter, + (0.6,0.6)
    J = base25.copy()
    amp = 0.02
    for idx, (x, y) in enumerate(J):
        i = idx % 5; j = idx // 5
        dx = amp * np.sin(np.pi * (i + 1) * (j + 2) / 7.0)
        dy = amp * np.cos(np.pi * (i + 2) * (j + 1) / 7.0)
        J[idx, 0] = np.clip(x + dx, 0.05, 0.95)
        J[idx, 1] = np.clip(y + dy, 0.05, 0.95)
    seeds.append(np.vstack([J, inter1]))

    # Seed E: rotated grid (~7 deg), clipped, + (0.6,0.6)
    E = base25.copy()
    ang = np.deg2rad(7.0)
    ca, sa = np.cos(ang), np.sin(ang)
    E[:, 0] -= 0.5; E[:, 1] -= 0.5
    x2 = ca * E[:, 0] - sa * E[:, 1]
    y2 = sa * E[:, 0] + ca * E[:, 1]
    E[:, 0] = x2 + 0.5; E[:, 1] = y2 + 0.5
    E = np.clip(E, 1e-3, 1 - 1e-3)
    seeds.append(np.vstack([E, inter1]))

    # Seed F: compact hex rows (sum=26): [5,6,5,6,4]
    seeds.append(hex_rows_seed([5, 6, 5, 6, 4]))

    # Seed G: compact hex rows (sum=26): [4,5,6,5,6]
    seeds.append(hex_rows_seed([4, 5, 6, 5, 6]))

    # Seed H: compact hex rows (sum=26): [4,5,4,5,4,4]
    seeds.append(hex_rows_seed([4, 5, 4, 5, 4, 4]))

    # Seed I: trimmed triangular lattice, select 26 best-margin points
    seeds.append(hex_trimmed_seed_26())

    return seeds


def hex_rows_seed(counts):
    """
    Construct a compact hex-like seed with given row counts (sum must be 26).
    Rows are horizontally staggered by 0.5*a on odd rows.
    """
    counts = list(counts)
    assert sum(counts) == 26
    rows = len(counts)
    rt3 = np.sqrt(3.0)
    # Determine spacing 'a' from vertical and per-row horizontal constraints with margins m=a/2
    a_vert = 1.0 / (1.0 + (rows - 1) * (rt3 / 2.0))
    offsets = [(0.5 if (r % 2 == 1) else 0.0) for r in range(rows)]
    a_hlist = [1.0 / (1.0 + offsets[r] + (counts[r] - 1)) for r in range(rows)]
    a = 0.998 * min(a_vert, min(a_hlist))
    m = 0.5 * a
    b = (rt3 / 2.0) * a
    centers = []
    for r in range(rows):
        y = m + r * b
        x0 = m + offsets[r] * a
        for k in range(counts[r]):
            centers.append([x0 + k * a, y])
    return np.array(centers, dtype=float)


def hex_trimmed_seed_26():
    """
    Triangular lattice within the unit square with small margin; pick 26 points with largest
    border margin to mitigate edge losses.
    """
    rt3 = np.sqrt(3.0)
    margin = 0.03
    spacings = [0.19, 0.186, 0.182]
    pts = None
    for s in spacings:
        vy = s * rt3 / 2.0
        ys = []
        y = margin
        while y <= 1.0 - margin + 1e-12:
            ys.append(y); y += vy
        cand = []
        for k, yy in enumerate(ys):
            x0 = margin + (0.5 * s if (k % 2) else 0.0)
            xx = x0
            while xx <= 1.0 - margin + 1e-12:
                cand.append((xx, yy))
                xx += s
        pts = np.array(cand, dtype=float)
        if pts.shape[0] >= 26:
            break
    b = np.minimum.reduce([pts[:, 0], 1 - pts[:, 0], pts[:, 1], 1 - pts[:, 1]])
    idx = np.argsort(-b, kind="mergesort")[:26]
    return pts[idx]


def compute_max_radii(centers):
    """
    Maximize sum of radii for fixed centers via LP:
      maximize sum r_i
      s.t. 0 <= r_i <= b_i, and r_i + r_j <= d_ij for all i<j.
    Uses SciPy HiGHS if available; otherwise falls back to a feasibility projector.
    """
    c = np.asarray(centers, float)
    n = c.shape[0]
    x, y = c[:, 0], c[:, 1]
    bcap = np.minimum.reduce([x, y, 1.0 - x, 1.0 - y])
    bcap = np.maximum(bcap, 0.0)

    # Pairwise distances
    I, J = np.triu_indices(n, k=1)
    d = np.linalg.norm(c[I] - c[J], axis=1)
    d = np.maximum(d, 1e-12)

    try:
        from scipy.optimize import linprog
        m = len(I)
        A_ub = np.zeros((m, n), dtype=float)
        A_ub[np.arange(m), I] = 1.0
        A_ub[np.arange(m), J] = 1.0
        bounds = [(0.0, float(bi)) for bi in bcap]
        cost = -np.ones(n, dtype=float)
        res = linprog(c=cost, A_ub=A_ub, b_ub=d, bounds=bounds, method="highs")
        if res.success and res.x is not None and np.all(np.isfinite(res.x)):
            r = np.asarray(res.x, dtype=float)
        else:
            r = project_feasible(c, bcap)
    except Exception:
        r = project_feasible(c, bcap)

    # Numerical cleanup: enforce any tiny residual pairwise violations
    r = np.clip(r, 0.0, bcap)
    for k in range(len(I)):
        i, j = I[k], J[k]
        s = r[i] + r[j]
        if s > d[k] + 1e-10:
            if r[i] >= r[j]:
                r[i] = max(0.0, d[k] - r[j])
            else:
                r[j] = max(0.0, d[k] - r[i])
    return np.clip(r, 0.0, bcap)


def project_feasible(centers, radii_caps, tol=1e-12, max_sweeps=600):
    """
    Fallback feasibility projection for fixed centers:
      start from border caps and iteratively shrink violating pairs.
    """
    c = np.asarray(centers, float)
    b = np.asarray(radii_caps, float).copy()
    r = np.clip(b, 0.0, 1.0)
    n = r.size
    I, J = np.triu_indices(n, 1)
    d = np.linalg.norm(c[I] - c[J], axis=1)
    for _ in range(max_sweeps):
        max_viol = 0.0
        for k in range(len(I)):
            i, j = I[k], J[k]
            s = r[i] + r[j] - d[k]
            if s > 0.0:
                max_viol = max(max_viol, s)
                delta = 0.5 * s
                di = min(delta, r[i]); dj = min(delta, r[j])
                need = s - (di + dj)
                if need > 0.0:
                    if r[i] - di >= r[j] - dj:
                        take = min(need, r[i] - di); di += take; need -= take
                    if need > 0.0:
                        dj += min(need, r[j] - dj)
                r[i] -= di; r[j] -= dj
        r = np.maximum(np.minimum(r, b), 0.0)
        if max_viol <= tol:
            break
    return r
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