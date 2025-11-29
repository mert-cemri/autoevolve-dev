"""Constructor-based circle packing for n=26 circles"""
import numpy as np


def construct_packing():
    """
    Constructs a packing of 26 circles in a unit square maximizing radii sum.
    Uses a hybrid approach:
    1. Physics Relaxation to find a high-quality topological arrangement.
    2. Coordinate Descent (Pattern Search) to optimize centers for the sum-of-radii metric.
    
    Returns:
        Tuple of (centers, radii, sum_of_radii)
    """
    n = 26
    best_res = (None, None, -1.0)
    
    # Use diverse seeds to explore different topological basins
    # 101: Hexagonal-like (dense), 42: Grid-like, 12345: Random
    for seed in [101, 42, 12345]:
        np.random.seed(seed)
        
        # --- 1. Initialization ---
        if seed == 101: 
            # Compact Hexagonal Cluster
            centers = []
            for r in range(6):
                for c in range(6):
                    centers.append([c*0.2 + (0.1 if r%2 else 0), r*0.1732])
            centers = np.array(centers)
            # Center and select 26 closest to center
            centers = centers - np.mean(centers, axis=0) + 0.5
            dists = np.sum((centers - 0.5)**2, axis=1)
            centers = centers[np.argsort(dists)[:n]]
            # Scale to approximate box
            centers = (centers - 0.5) * 0.8 + 0.5
        elif seed == 42:
            # 5x5 Grid + 1
            g = np.linspace(0.1, 0.9, 5)
            x, y = np.meshgrid(g, g)
            centers = np.vstack([np.column_stack([x.ravel(), y.ravel()]), [0.5, 0.5]])
            centers += np.random.normal(0, 0.01, (n, 2))
        else:
            # Random
            centers = np.random.rand(n, 2) * 0.8 + 0.1
            
        centers = np.clip(centers, 0.01, 0.99)
        
        # --- 2. Physics Relaxation ---
        # Minimizes overlap energy to separate circles (Equal Circle Packing)
        lr, steps = 0.01, 400
        for i in range(steps):
            # Anneal target diameter from 0.05 to 0.22
            target_d = 0.05 + 0.17 * (i / steps)
            forces = np.zeros_like(centers)
            
            # Wall Repulsion
            m = target_d / 2
            forces += np.maximum(0, m - centers) - np.maximum(0, centers - (1 - m))
            
            # Pairwise Repulsion
            diff = centers[:, None, :] - centers[None, :, :]
            d = np.sqrt(np.sum(diff**2, axis=2))
            np.fill_diagonal(d, np.inf)
            
            mask = d < target_d
            if np.any(mask):
                with np.errstate(divide='ignore'):
                    f = (target_d - d) / d
                    f[~mask] = 0
                    forces += np.sum(diff * f[..., None], axis=1)
            
            centers = np.clip(centers + forces * lr, 0.001, 0.999)
            
        # --- 3. Coordinate Descent (Pattern Search) ---
        # Optimize centers specifically for the sum-of-radii objective (Unequal Circles)
        step_size = 0.01
        curr_radii = get_radii(centers, fast=True)
        curr_s = np.sum(curr_radii)
        
        # Optimization loop
        for _ in range(120):
            improved = False
            # Iterate in random order
            for i in np.random.permutation(n):
                orig = centers[i].copy()
                best_loc_s, best_loc = curr_s, None
                
                # Check 4 cardinal directions
                for move in [[step_size,0], [-step_size,0], [0,step_size], [0,-step_size]]:
                    centers[i] = np.clip(orig + move, 0.001, 0.999)
                    # Fast evaluation
                    s = np.sum(get_radii(centers, fast=True))
                    if s > best_loc_s:
                        best_loc_s, best_loc = s, centers[i].copy()
                
                # Update if better
                if best_loc is not None:
                    centers[i] = best_loc
                    curr_s = best_loc_s
                    improved = True
                else:
                    centers[i] = orig
            
            # Adaptive step size
            step_size *= 0.95 if improved else 0.5
            if step_size < 1e-4: break

        # --- 4. Final Radius Assignment ---
        # Thorough search for best radii
        radii = get_radii(centers, fast=False)
        total = np.sum(radii)
        
        if total > best_res[2]:
            best_res = (centers.copy(), radii, total)
            
    return best_res


def get_radii(centers, fast=False):
    """
    Computes valid radii for centers using Baseline + Greedy Expansion.
    fast=True uses deterministic order for stability in optimization.
    fast=False uses multiple random orders for quality.
    """
    n = len(centers)
    # Wall constraints
    w_lim = np.minimum(centers, 1 - centers).min(axis=1)
    # Pairwise distances
    diff = centers[:, None, :] - centers[None, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=2))
    np.fill_diagonal(dists, np.inf)
    
    # Baseline: Equal sharing (Voronoi)
    base_r = w_lim.copy()
    for i in range(n):
        base_r[i] = min(base_r[i], np.min(dists[i])/2.0)
        
    best_r, best_s = base_r, np.sum(base_r)
    
    # Expansion orders
    orders = [np.argsort(w_lim)] # Deterministic
    if not fast:
        orders.append(np.argsort(w_lim)[::-1])
        for _ in range(30): orders.append(np.random.permutation(n))
            
    # Greedy Expansion
    for order in orders:
        curr_r = base_r.copy()
        for i in order:
            # Expand as much as possible given neighbors
            # r_i <= dist_ij - r_j
            curr_r[i] = min(w_lim[i], np.min(dists[i] - curr_r))
            
        s = np.sum(curr_r)
        if s > best_s:
            best_s, best_r = s, curr_r.copy()
            
    return best_r


def run_packing():
    """Run the circle packing constructor for n=26"""
    return construct_packing()


def visualize(centers, radii):
    """Visualize the circle packing"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, linestyle='--', alpha=0.3)

    for i, (center, radius) in enumerate(zip(centers, radii)):
        circle = Circle(center, radius, alpha=0.6, ec='black')
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center", fontsize=8)

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.4f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii}")
    # visualize(centers, radii)