# EVOLVE-BLOCK-START
import numpy as np

def construct_packing():
    """
    Jointly optimize centers and radii with SLSQP to maximize sum of radii
    under non-overlap and unit-square containment constraints.
    Seed: 5x5 grid (R=0.1) + one extra center in a grid hole.
    """
    n = 26
    # Seed centers: 5x5 grid with spacing 0.2 and one extra at (0.6,0.6)
    R = 0.10
    xs = R + 2 * R * np.arange(5)
    centers = np.array([[x, y] for y in xs for x in xs] + [[xs[2] + R, xs[2] + R]], dtype=float)
    # Seed radii: conservative feasible initial guess
    r0 = compute_max_radii(centers)
    r0 *= 0.98  # slight slack to help SLSQP

    # Try to optimize with SciPy SLSQP
    try:
        from scipy.optimize import minimize

        # Variable vector z = [x_1, y_1, ..., x_n, y_n, r_1, ..., r_n]
        def pack_z(c, r):
            return np.concatenate([c.ravel(), r])

        def unpack_z(z):
            c = z[: 2 * n].reshape(n, 2)
            r = z[2 * n :]
            return c, r

        # Objective: maximize sum(r_i) <=> minimize -sum(r_i)
        def obj(z):
            _, r = unpack_z(z)
            return -float(np.sum(r))

        # Analytic gradient of objective
        def obj_jac(z):
            g = np.zeros_like(z)
            g[2 * n :] = -1.0
            return g

        # Constraint helpers
        I, J = np.triu_indices(n, k=1)

        def cons_border(z):
            c, r = unpack_z(z)
            x = c[:, 0]; y = c[:, 1]
            # All must be >= 0: x - r, 1 - x - r, y - r, 1 - y - r
            return np.concatenate([x - r, 1.0 - x - r, y - r, 1.0 - y - r])

        def cons_pairs(z):
            c, r = unpack_z(z)
            dij = np.linalg.norm(c[I] - c[J], axis=1)
            return dij - (r[I] + r[J])

        # Bounds: x,y in [0,1], r in [0,1]
        bounds = [(0.0, 1.0)] * (2 * n) + [(0.0, 1.0)] * n

        # Constraints list: vectorized inequalities
        constraints = [
            {"type": "ineq", "fun": cons_border},
            {"type": "ineq", "fun": cons_pairs},
        ]

        z0 = pack_z(centers, r0)
        res = minimize(
            obj,
            z0,
            method="SLSQP",
            jac=obj_jac,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000, "ftol": 1e-12, "disp": False},
        )

        if res.success and np.isfinite(res.fun):
            c_opt, r_opt = unpack_z(res.x)
        else:
            # Fall back to initial seed if optimizer fails
            c_opt, r_opt = centers.copy(), r0.copy()
    except Exception:
        # SciPy not available: keep seed (ensures functionality)
        c_opt, r_opt = centers.copy(), r0.copy()

    # Final feasibility projection to handle tiny violations
    r_opt = project_feasible(c_opt, r_opt)

    # If projection yielded worse sum or NaNs (shouldn't), fallback to safe seed
    if not np.all(np.isfinite(r_opt)) or np.sum(r_opt) < np.sum(r0) * 0.99:
        c_opt, r_opt = centers, r0

    return c_opt, r_opt, float(np.sum(r_opt))


def project_feasible(centers, radii, tol=1e-12, max_sweeps=2000):
    """
    Project radii to satisfy:
      - 0 <= r_i <= border cap
      - r_i + r_j <= ||c_i - c_j|| for all i < j
    Centers remain fixed.
    """
    c = centers
    r = np.asarray(radii, dtype=float).copy()
    n = len(r)
    # Border caps
    b = np.minimum.reduce([c[:, 0], c[:, 1], 1.0 - c[:, 0], 1.0 - c[:, 1]])
    b = np.maximum(b, 0.0)
    r = np.clip(r, 0.0, b)

    I, J = np.triu_indices(n, k=1)
    d = np.linalg.norm(c[I] - c[J], axis=1)

    for _ in range(max_sweeps):
        max_viol = 0.0
        # Pairwise tightening
        for k in range(len(I)):
            i = I[k]; j = J[k]
            s = r[i] + r[j] - d[k]
            if s > 0.0:
                max_viol = max(max_viol, s)
                # Reduce both radii as evenly as possible without going negative
                delta = 0.5 * s
                di = min(delta, r[i])
                dj = min(delta, r[j])
                need = s - (di + dj)
                if need > 0.0:
                    # take remaining from the one with more room
                    if r[i] - di >= r[j] - dj:
                        take = min(need, r[i] - di)
                        di += take
                        need -= take
                    if need > 0.0:
                        dj += min(need, r[j] - dj)
                r[i] -= di
                r[j] -= dj
        # Enforce border and non-negativity
        r = np.clip(r, 0.0, b)
        if max_viol <= tol:
            break
    return r


def compute_max_radii(centers, max_iter=2000, tol=1e-12):
    """
    Conservative feasibility projector for fixed centers:
    r_i <= border cap and r_i + r_j <= d_ij
    """
    n = centers.shape[0]
    x = centers[:, 0]; y = centers[:, 1]
    border = np.minimum.reduce([x, y, 1 - x, 1 - y])

    # Precompute distances
    D = np.sqrt(((centers[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(D, np.inf)

    # Start from half of nearest distance (safe-ish), clipped by borders
    r = 0.5 * np.min(D, axis=1)
    r = np.minimum(r, border)
    r = np.maximum(r, 0.0)

    for _ in range(max_iter):
        changed = False
        # Enforce borders
        new_r = np.minimum(r, border)
        if np.any(new_r + tol < r):
            r = new_r
            changed = True
        # Enforce pairwise constraints
        for i in range(n):
            for j in range(i + 1, n):
                s = r[i] + r[j]
                dij = D[i, j]
                if s > dij + tol:
                    excess = s - dij
                    # Shrink both as evenly as possible
                    delta = 0.5 * excess
                    di = min(delta, r[i])
                    dj = min(delta, r[j])
                    need = excess - (di + dj)
                    if need > 0.0:
                        if r[i] - di >= r[j] - dj:
                            take = min(need, r[i] - di)
                            di += take
                            need -= take
                        if need > 0.0:
                            dj += min(need, r[j] - dj)
                    r[i] = max(0.0, r[i] - di)
                    r[j] = max(0.0, r[j] - dj)
                    changed = True
        if not changed:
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
    visualize(centers, radii)