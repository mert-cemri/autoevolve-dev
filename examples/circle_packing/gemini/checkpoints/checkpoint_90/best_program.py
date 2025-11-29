"""Constructor-based circle packing for n=26 circles"""
import numpy as np


def construct_packing():
    """
    Constructs a packing of 26 circles in a unit square maximizing radii sum.
    Uses a hybrid approach:
    1. Physics Relaxation with variable target sizes to explore unequal packings.
    2. Coordinate Descent (Pattern Search) to optimize centers.
    3. Robust Radius Optimization using Baseline and Pure Greedy strategies.
    
    Returns:
        Tuple of (centers, radii, sum_of_radii)
    """
    n = 26
    best_res = (None, None, -1.0)
    
    # Diverse seeds for topological exploration
    # 77: Staggered Rows (Optimized for n=26)
    # 101: Hexagonal Lattice
    # 42: Grid-like
    # 12345: Random
    seeds = [77, 101, 42, 12345]
    
    for seed in seeds:
        np.random.seed(seed)
        
        # --- 1. Initialization ---
        if seed == 77:
            # Staggered Rows optimized for square aspect ratio
            # Pattern: 4, 5, 4, 5, 4, 4 (Sum=26)
            centers = []
            rows = [4, 5, 4, 5, 4, 4]
            # Estimate spacing based on filling unit square
            dy = 0.15 # Approx vertical spacing
            y_start = (1.0 - dy * (len(rows)-1)) / 2
            
            for r_i, count in enumerate(rows):
                y = y_start + r_i * dy
                # Center the row horizontally
                # Spacing approx 0.17
                spacing = 0.17
                width = (count - 1) * spacing
                x_start = (1.0 - width) / 2
                for c_i in range(count):
                    centers.append([x_start + c_i * spacing, y])
            centers = np.array(centers)
            # Add noise
            centers += np.random.normal(0, 0.01, (len(centers), 2))
            # Fallback if logic fails
            if len(centers) != n: 
                centers = np.random.rand(n, 2) * 0.8 + 0.1
            
        elif seed == 101:
            # Hexagonal Cluster
            pts = []
            for r in range(7):
                for c in range(7):
                    pts.append([c * 0.2 + (0.1 if r%2 else 0), r * 0.173])
            pts = np.array(pts)
            pts = pts - np.mean(pts, axis=0) + 0.5
            dists = np.sum((pts - 0.5)**2, axis=1)
            centers = pts[np.argsort(dists)[:n]]
            mn, mx = centers.min(axis=0), centers.max(axis=0)
            centers = (centers - mn) / (mx - mn) * 0.8 + 0.1
            
        elif seed == 42:
            # 5x5 Grid + 1
            g = np.linspace(0.1, 0.9, 5)
            x, y = np.meshgrid(g, g)
            centers = np.vstack([np.column_stack([x.ravel(), y.ravel()]), [0.5, 0.5]])
            centers += np.random.normal(0, 0.01, (n, 2))
            
        else:
            # Random
            centers = np.random.rand(n, 2) * 0.8 + 0.1
            
        # Ensure count and bounds
        if len(centers) < n:
            centers = np.vstack([centers, np.random.rand(n-len(centers), 2)])
        centers = centers[:n]
        centers = np.clip(centers, 0.01, 0.99)
        
        # --- 2. Physics Relaxation ---
        lr = 0.01
        
        # Phase A: Equal Targets (300 steps)
        # Establish a good distribution
        for i in range(300):
            target_d = 0.05 + 0.16 * (i / 300)
            forces = compute_forces(centers, target_d)
            centers += forces * lr
            centers = np.clip(centers, 0.001, 0.999)
            
        # Phase B: Variable Potentials (200 steps)
        # Break symmetry to allow unequal sizes
        potentials = np.random.rand(n) * 0.1 + 0.95 # 0.95 to 1.05
        potentials /= np.mean(potentials)
        
        for i in range(200):
            base_d = 0.22 
            radii_target = (base_d / 2) * potentials
            
            forces = np.zeros_like(centers)
            # Wall Repulsion
            forces += np.maximum(0, radii_target[:,None] - centers)
            forces -= np.maximum(0, centers - (1 - radii_target[:,None]))
            
            # Pairwise
            diff = centers[:, None, :] - centers[None, :, :]
            d = np.sqrt(np.sum(diff**2, axis=2))
            np.fill_diagonal(d, np.inf)
            
            target_dist = radii_target[:, None] + radii_target[None, :]
            mask = d < target_dist
            if np.any(mask):
                with np.errstate(divide='ignore', invalid='ignore'):
                    f = (target_dist - d) / d
                    f[~mask] = 0
                    forces += np.sum(diff * f[..., None], axis=1)
            
            centers += forces * lr
            centers = np.clip(centers, 0.001, 0.999)

        # --- 3. Coordinate Descent (Pattern Search) ---
        step_size = 0.01
        curr_radii = get_radii(centers, fast=True)
        curr_s = np.sum(curr_radii)
        
        # Optimization loop
        for _ in range(150):
            improved = False
            # Iterate in random order
            for i in np.random.permutation(n):
                orig = centers[i].copy()
                best_loc_s, best_loc = curr_s, None
                
                # Check 4 cardinal directions
                for move in [[step_size, 0], [-step_size, 0], [0, step_size], [0, -step_size]]:
                    centers[i] = np.clip(orig + move, 0.001, 0.999)
                    s = np.sum(get_radii(centers, fast=True))
                    if s > best_loc_s + 1e-7:
                        best_loc_s, best_loc = s, centers[i].copy()
                
                if best_loc is not None:
                    centers[i] = best_loc
                    curr_s = best_loc_s
                    improved = True
                else:
                    centers[i] = orig
            
            step_size *= 0.9 if improved else 0.6
            if step_size < 1e-4: break

        # --- 4. Final Radius Assignment ---
        radii = get_radii(centers, fast=False)
        total = np.sum(radii)
        
        if total > best_res[2]:
            best_res = (centers.copy(), radii, total)
            
    return best_res


def compute_forces(centers, target_d):
    """Helper for physics relaxation"""
    forces = np.zeros_like(centers)
    m = target_d / 2
    forces += np.maximum(0, m - centers) - np.maximum(0, centers - (1 - m))
    
    diff = centers[:, None, :] - centers[None, :, :]
    d = np.sqrt(np.sum(diff**2, axis=2))
    np.fill_diagonal(d, np.inf)
    
    mask = d < target_d
    if np.any(mask):
        with np.errstate(divide='ignore', invalid='ignore'):
            f = (target_d - d) / d
            f[~mask] = 0
            forces += np.sum(diff * f[..., None], axis=1)
    return forces


def get_radii(centers, fast=False):
    """
    Computes valid radii using multiple greedy strategies.
    strategies: Baseline Expansion and Pure Greedy.
    """
    n = len(centers)
    w_lim = np.minimum(centers, 1 - centers).min(axis=1)
    
    diff = centers[:, None, :] - centers[None, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=2))
    np.fill_diagonal(dists, np.inf)
    
    # Baseline: Equal sharing
    base_r = w_lim.copy()
    for i in range(n):
        base_r[i] = min(base_r[i], np.min(dists[i])/2.0)
        
    best_r, best_s = base_r, np.sum(base_r)
    
    # Define strategies
    # Each strategy is (start_radii_type, order)
    strategies = []
    
    # Fast mode: minimal strategies for speed
    if fast:
        strategies.append(('base', np.argsort(w_lim))) # Deterministic
    else:
        # Full mode: extensive search
        # 1. Baseline Expansion (Random orders)
        for _ in range(25):
            strategies.append(('base', np.random.permutation(n)))
        # 2. Pure Greedy (Random orders) - Allows unequal circles
        for _ in range(25):
            strategies.append(('zero', np.random.permutation(n)))
        # 3. Deterministic fallbacks
        strategies.append(('base', np.argsort(w_lim)))
        strategies.append(('zero', np.argsort(w_lim)))
            
    for strat_type, order in strategies:
        if strat_type == 'base':
            curr_r = base_r.copy()
        else: # 'zero'
            curr_r = np.zeros(n)
            
        for i in order:
            # Constraint 1: Walls
            lim = w_lim[i]
            # Constraint 2: Neighbors (r_i <= d_ij - r_j)
            # Note: r_j is the current radius of j.
            # If j hasn't been visited in 'zero' mode, r_j=0, so r_i can be up to d_ij.
            # If j visited, r_j is set.
            n_cons = dists[i] - curr_r
            lim = min(lim, np.min(n_cons))
            
            # Apply
            if strat_type == 'base':
                if lim > curr_r[i]: curr_r[i] = lim
            else:
                curr_r[i] = max(0, lim)
                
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