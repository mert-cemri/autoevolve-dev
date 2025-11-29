# EVOLVE-BLOCK-START
"""Constructor-based circle packing for n=26 circles"""
import numpy as np


def construct_packing():
    """
    Constructs a packing of 26 circles in a unit square maximizing radii sum.
    Uses physics relaxation with annealing and a greedy radius expansion.
    
    Returns:
        Tuple of (centers, radii, sum_of_radii)
    """
    n = 26
    best_res = (None, None, -1.0)
    
    # Try multiple initializations to avoid local optima
    # 1. Grid-based (structured)
    # 2. Random (unstructured)
    seeds = [42, 101, 777]
    
    for seed in seeds:
        np.random.seed(seed)
        
        # Initialize centers
        if seed == 42:
            # 5x5 grid + 1 in center
            g = np.linspace(0.1, 0.9, 5)
            x, y = np.meshgrid(g, g)
            centers = np.column_stack([x.flatten(), y.flatten()])
            centers = np.vstack([centers, [0.5, 0.5]])
            # Add noise to break symmetry
            centers += np.random.normal(0, 0.01, (n, 2))
        else:
            # Random initialization
            centers = np.random.rand(n, 2) * 0.8 + 0.1
            
        centers = np.clip(centers, 0.01, 0.99)

        # Physics relaxation to maximize separation
        # We anneal the target diameter from small to large
        # Max possible equal diameter is approx 0.20
        lr = 0.01
        steps = 800
        
        for step in range(steps):
            # Annealing schedule
            progress = step / steps
            target_d = 0.05 + (0.21 - 0.05) * progress
            
            forces = np.zeros_like(centers)
            
            # 1. Wall repulsion
            # Keep centers at least target_d/2 from walls
            r_margin = target_d / 2
            # Left/Bottom
            forces += np.maximum(0, r_margin - centers)
            # Right/Top
            forces -= np.maximum(0, centers - (1 - r_margin))
            
            # 2. Pairwise repulsion
            # Brute force N^2 is fast enough for N=26
            for i in range(n):
                for j in range(i + 1, n):
                    delta = centers[i] - centers[j]
                    dist_sq = np.sum(delta**2)
                    dist = np.sqrt(dist_sq)
                    
                    if dist < target_d and dist > 1e-9:
                        # Repulsive force
                        f = delta * (target_d - dist) / dist
                        forces[i] += f
                        forces[j] -= f
            
            # Update positions
            centers += forces * lr
            # Clip to unit square
            centers = np.clip(centers, 0.001, 0.999)

        # Compute optimal radii for these centers
        radii = compute_max_radii(centers)
        total_radii = np.sum(radii)
        
        if total_radii > best_res[2]:
            best_res = (centers.copy(), radii.copy(), total_radii)
            
    return best_res


def compute_max_radii(centers):
    """
    Compute maximum valid radii for fixed centers.
    Uses a randomized greedy strategy to maximize sum of radii.
    """
    n = len(centers)
    
    # Precompute constraints
    # Max radius limited by walls
    wall_limits = np.minimum(centers[:, 0], 1 - centers[:, 0])
    wall_limits = np.minimum(wall_limits, np.minimum(centers[:, 1], 1 - centers[:, 1]))
    
    # Distance matrix
    dists = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(centers[i] - centers[j])
            dists[i, j] = dists[j, i] = d
            
    best_radii = np.zeros(n)
    best_sum = -1.0
    
    # Try different expansion orders
    indices = np.arange(n)
    for _ in range(20):
        np.random.shuffle(indices)
        
        # Start with a safe baseline: equal circles
        # r = min(dist)/2
        current_radii = np.zeros(n)
        for i in range(n):
            r = wall_limits[i]
            for j in range(n):
                if i != j:
                    r = min(r, dists[i, j] / 2.0)
            current_radii[i] = r
            
        # Greedily expand
        changed = True
        while changed:
            changed = False
            for i in indices:
                # Calculate max possible radius for i
                new_r = wall_limits[i]
                for j in range(n):
                    if i != j:
                        # Constraint: r_i + r_j <= dist
                        allowed = dists[i, j] - current_radii[j]
                        new_r = min(new_r, allowed)
                
                # If we can expand significantly
                if new_r > current_radii[i] + 1e-6:
                    current_radii[i] = new_r
                    changed = True
                    
        current_sum = np.sum(current_radii)
        if current_sum > best_sum:
            best_sum = current_sum
            best_radii = current_radii.copy()
            
    return best_radii
# EVOLVE-BLOCK-END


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