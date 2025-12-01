# EVOLVE-BLOCK-START
import numpy as np

def construct_packing():
    """
    Deterministic constructor for 26 circles:
    - Build several explicit seed layouts (grid + interstitial, slightly biased grid, gentle jitter),
      each with fixed centers and radii computed by a feasibility projector.
    - If SciPy is available, refine each seed jointly over centers and radii via SLSQP under exact
      non-overlap and border constraints, then pick the best result.
    - Else, return the best seed after feasibility projection.
    """
    seeds = generate_seeds()
    best = None

    # Compute a feasible radii set for each seed (no SciPy required)
    for C in seeds:
        r = compute_max_radii(C)
        sr = float(r.sum())
        cand = (C.copy(), r.copy(), sr)
        if best is None or sr > best[2]:
            best = cand

    # Try SLSQP refinement if available
    try:
        from scipy.optimize import minimize

        def pack_z(c, r):
            return np.concatenate([c.ravel(), r])

        def unpack_z(z, n):
            c = z[: 2 * n].reshape(n, 2)
            r = z[2 * n :]
            return c, r

        def obj(z, n):
            r = z[2 * n :]
            return -float(np.sum(r))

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

        refined_best = None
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
                options={"maxiter": 3000, "ftol": 1e-12, "disp": False},
            )
            if not (res.success and np.isfinite(res.fun)):
                # Keep the seed if optimizer didn't improve
                Ccand, rcand = C.copy(), r0.copy()
            else:
                Ccand, rcand = unpack_z(res.x, n)
                # Final robust feasibility projection for numerical safety
                rcand = project_feasible(Ccand, rcand)

            sr = float(np.sum(rcand))
            if (refined_best is None) or (sr > refined_best[2]):
                refined_best = (Ccand, rcand, sr)

        # Accept refined best if it beats the best seed
        if refined_best is not None and refined_best[2] >= best[2]:
            best = refined_best
    except Exception:
        # SciPy not available; keep the best seed result
        pass

    return best[0], best[1], best[2]


def generate_seeds():
    """
    Build a small set of deterministic center layouts designed to harvest interior space.
    Returns a list of (26,2) center arrays.
    """
    seeds = []
    # Base 5x5 grid with spacing 0.2 and extra circle in a grid hole
    R = 0.10
    xs = R + 2 * R * np.arange(5)
    base_grid = np.array([[x, y] for y in xs for x in xs], dtype=float)

    # Seed A: base grid + interstitial at (0.6, 0.6)
    A = np.vstack([base_grid, np.array([[xs[2] + R, xs[2] + R]])])
    seeds.append(A)

    # Seed B: base grid + interstitial at (0.6, 0.4)
    B = np.vstack([base_grid, np.array([[xs[2] + R, xs[2] - R]])])
    seeds.append(B)

    # Seed C: "outward-biased" grid (push row/col 3 slightly out, row/col 1 slightly in), plus the (0.6,0.6) hole
    shift = np.array([0.0, -0.03, 0.0, 0.03, 0.0])
    C = base_grid.copy()
    for k in range(25):
        i = k % 5  # x index
        j = k // 5  # y index
        C[k, 0] += shift[i]
        C[k, 1] += shift[j]
    C = np.vstack([C, np.array([[xs[2] + R, xs[2] + R]])])
    # Clamp to [0,1] with small interior margin to avoid immediate border violations
    C = np.clip(C, 1e-6, 1 - 1e-6)
    seeds.append(C)

    # Seed D: gentle deterministic jitter to break perfect symmetry, + (0.6,0.6) hole
    J = base_grid.copy()
    amp = 0.02
    for idx, (x, y) in enumerate(J):
        i = idx % 5
        j = idx // 5
        dx = amp * np.sin(np.pi * (i + 1) * (j + 2) / 7.0)
        dy = amp * np.cos(np.pi * (i + 2) * (j + 1) / 7.0)
        J[idx, 0] = np.clip(x + dx, 0.05, 0.95)
        J[idx, 1] = np.clip(y + dy, 0.05, 0.95)
    J = np.vstack([J, np.array([[xs[2] + R, xs[2] + R]])])
    seeds.append(J)

    return seeds


def project_feasible(centers, radii, tol=1e-12, max_sweeps=400):
    """
    Feasibility projection for fixed centers:
      - 0 <= r_i <= border cap b_i
      - r_i + r_j <= d_ij for all i<j
    Shrinks radii by evenly distributing excess on violating pairs.
    """
    c = np.asarray(centers, float)
    r = np.asarray(radii, float).copy()
    n = len(r)
    # Border caps
    b = np.minimum.reduce([c[:, 0], c[:, 1], 1.0 - c[:, 0], 1.0 - c[:, 1]])
    b = np.maximum(b, 0.0)
    r = np.clip(r, 0.0, b)

    I, J = np.triu_indices(n, k=1)
    d = np.linalg.norm(c[I] - c[J], axis=1)

    for _ in range(max_sweeps):
        max_viol = 0.0
        for k in range(len(I)):
            i = I[k]; j = J[k]
            s = r[i] + r[j] - d[k]
            if s > 0.0:
                max_viol = max(max_viol, s)
                # Split excess fairly, but don't go negative
                delta = 0.5 * s
                di = min(delta, r[i])
                dj = min(delta, r[j])
                need = s - (di + dj)
                if need > 0.0:
                    # take remaining from the one with more slack to border cap
                    slack_i = r[i]
                    slack_j = r[j]
                    if slack_i >= slack_j:
                        take = min(need, slack_i - di)
                        di += take
                        need -= take
                    if need > 0.0:
                        dj += min(need, slack_j - dj)
                r[i] -= di
                r[j] -= dj
        r = np.clip(r, 0.0, b)
        if max_viol <= tol:
            break
    return r


def compute_max_radii(centers, max_sweeps=400, tol=1e-12):
    """
    Maximize sum of radii for fixed centers under:
        0 <= r_i <= b_i  and  r_i + r_j <= d_ij
    via starting from border caps and projecting to feasibility.
    """
    c = np.asarray(centers, float)
    b = np.minimum.reduce([c[:, 0], c[:, 1], 1.0 - c[:, 0], 1.0 - c[:, 1]])
    r0 = np.clip(b, 0.0, 1.0)
    return project_feasible(c, r0, tol=tol, max_sweeps=max_sweeps)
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