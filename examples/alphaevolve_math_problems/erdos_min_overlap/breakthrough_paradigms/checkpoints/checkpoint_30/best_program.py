# EVOLVE-BLOCK-START
import jax
import jax.numpy as jnp
import optax
import numpy as np
from dataclasses import dataclass
import tqdm


@dataclass
class Hyperparameters:
    num_intervals: int = 200
    learning_rate: float = 0.02
    num_steps: int = 6000  # steps per restart
    penalty_strength: float = 0.0  # unused in projected method; kept for compatibility
    restarts: int = 5
    use_smooth_max: bool = False  # subgradient of argmax by default
    smooth_max_temperature: float = 0.01
    use_symmetry: bool = True


class ErdosOptimizer:
    """
    Finds a step function h that minimizes the maximum overlap integral.
    """

    def __init__(self, hypers: Hyperparameters):
        self.hypers = hypers
        self.domain_width = 2.0
        self.dx = self.domain_width / self.hypers.num_intervals

    def _objective_fn(self, latent_h_values: jnp.ndarray) -> jnp.ndarray:
        """
        The loss combines a smooth max of the overlap integral with an optional small constraint penalty.
        Enforce exact integral via a differentiable scalar shift solved by Newton's method.
        """
        N = self.hypers.num_intervals
        # Symmetric parameterization (reduces search space)
        if self.hypers.use_symmetry and latent_h_values.shape[0] != N:
            z = jnp.concatenate([latent_h_values, latent_h_values[::-1]])
        else:
            z = latent_h_values

        # Calibrate a scalar shift s so that sum(sigmoid(z+s)) == N/2 (integral = 1 exactly in the limit)
        T = N / 2.0
        s = 0.0
        for _ in range(10):
            u = jax.nn.sigmoid(z + s)
            g = jnp.sum(u) - T
            gp = jnp.sum(u * (1.0 - u)) + 1e-8
            s = s - g / gp
        h = jax.nn.sigmoid(z + s)

        # Calculate the primary objective (max correlation) using a smooth max for better gradients
        j = 1.0 - h
        h_padded = jnp.pad(h, (0, N))
        j_padded = jnp.pad(j, (0, N))
        corr_fft = jnp.fft.fft(h_padded) * jnp.conj(jnp.fft.fft(j_padded))
        correlation = jnp.fft.ifft(corr_fft).real
        scaled_correlation = correlation * self.dx

        m = jnp.max(scaled_correlation)
        tau = self.hypers.smooth_max_temperature
        objective_loss = m + tau * jnp.log(jnp.sum(jnp.exp((scaled_correlation - m) / tau)))

        # Optional tiny penalty in case Newton doesn't fully converge
        integral_h = jnp.sum(h) * self.dx
        constraint_loss = (integral_h - 1.0) ** 2

        total_loss = objective_loss + self.hypers.penalty_strength * constraint_loss
        return total_loss

    def run_optimization(self):
        # Projected subgradient method with capped-simplex projection and numpy.clip
        N = self.hypers.num_intervals
        dx = self.dx
        target_sum = 1.0 / dx  # sum(h) must equal this
        use_sym = self.hypers.use_symmetry and (N % 2 == 0)

        def fft_valid_corr(h):
            # compute valid nonnegative-shift linear correlation s_k = sum_j h_j*(1 - h_{j+k})
            j = 1.0 - h
            h_pad = np.concatenate([h, np.zeros(N, dtype=h.dtype)])
            j_pad = np.concatenate([j, np.zeros(N, dtype=j.dtype)])
            corr = np.fft.ifft(np.fft.fft(h_pad) * np.conj(np.fft.fft(j_pad))).real
            return corr[: N + 1]

        def subgrad_for_k(h, k):
            # grad wrt h of s_k = sum_{j=0}^{N-1-k} h_j * (1 - h_{j+k})
            g = np.zeros_like(h)
            if 0 <= k <= N - 1:
                g[: N - k] += (1.0 - h[k:])
                g[k:] += -h[: N - k]
            # when k == N, s_k == 0 (due to zero-padding); gradient is zero
            return dx * g  # account for the dx scaling in the objective

        def project_capped_simplex(y, s, upper=1.0, tol=1e-10, maxit=60):
            # Solve min ||x - y||^2 s.t. sum x = s, 0<=x<=upper via thresholding x=clip(y-tau,0,upper)
            n = y.size
            s = float(np.clip(s, 0.0, upper * n))
            if s == 0.0:
                return np.zeros_like(y)
            if s == upper * n:
                return np.full_like(y, upper)
            lo = float(y.min() - upper)
            hi = float(y.max())
            for _ in range(maxit):
                tau = 0.5 * (lo + hi)
                x = np.clip(y - tau, 0.0, upper)
                cur = float(x.sum())
                if cur > s:
                    lo = tau
                else:
                    hi = tau
                if hi - lo < tol:
                    break
            tau = 0.5 * (lo + hi)
            return np.clip(y - tau, 0.0, upper)

        def build_h_from_u(u):
            # mirror to enforce even symmetry on [0,2] discretization
            return np.concatenate([u, u[::-1]], axis=0)

        def eval_c5(h):
            c = fft_valid_corr(h) * dx
            return float(np.max(c))

        # Adam optimizer (numpy)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        best_h = None
        best_c5 = float("inf")

        rng = np.random.default_rng(42)
        steps = self.hypers.num_steps
        restarts = self.hypers.restarts
        base_lr = self.hypers.learning_rate

        print(f"Projected subgradient optimization with N={N}, restarts={restarts}, steps/restart={steps}")

        for r in range(restarts):
            if use_sym:
                nvar = N // 2
                s_req = 0.5 * target_sum
                # start from feasible uniform with small noise
                u = np.full(nvar, s_req / nvar) + 0.05 * rng.standard_normal(nvar)
                u = project_capped_simplex(np.clip(u, 0.0, 1.0), s_req, upper=1.0)
                m = np.zeros_like(u)
                v = np.zeros_like(u)
            else:
                nvar = N
                s_req = target_sum
                h = np.full(nvar, s_req / nvar) + 0.05 * rng.standard_normal(nvar)
                h = project_capped_simplex(np.clip(h, 0.0, 1.0), s_req, upper=1.0)
                m = np.zeros_like(h)
                v = np.zeros_like(h)

            for t in tqdm.tqdm(range(1, steps + 1), desc=f"Restart {r+1}/{restarts}", leave=False):
                lr_t = base_lr / np.sqrt(1.0 + 0.0005 * t)  # mild decay

                if use_sym:
                    h = build_h_from_u(u)
                # compute argmax-k correlation via FFT
                c_valid = fft_valid_corr(h)
                k_star = int(np.argmax(c_valid))
                # subgradient for the active k*
                g_full = subgrad_for_k(h, k_star)

                if use_sym:
                    # accumulate gradient on the unique half
                    g_u = g_full[: nvar] + g_full[::-1][: nvar]
                    # Adam update
                    m = beta1 * m + (1.0 - beta1) * g_u
                    v = beta2 * v + (1.0 - beta2) * (g_u * g_u)
                    mhat = m / (1.0 - beta1 ** t)
                    vhat = v / (1.0 - beta2 ** t)
                    u = u - lr_t * (mhat / (np.sqrt(vhat) + eps))
                    # project back to feasible set exactly
                    u = np.clip(u, 0.0, 1.0)
                    u = project_capped_simplex(u, s_req, upper=1.0)
                    h = build_h_from_u(u)  # refresh h for next iteration
                else:
                    g = g_full
                    m = beta1 * m + (1.0 - beta1) * g
                    v = beta2 * v + (1.0 - beta2) * (g * g)
                    mhat = m / (1.0 - beta1 ** t)
                    vhat = v / (1.0 - beta2 ** t)
                    h = h - lr_t * (mhat / (np.sqrt(vhat) + eps))
                    # project back to feasible set exactly
                    h = np.clip(h, 0.0, 1.0)
                    h = project_capped_simplex(h, s_req, upper=1.0)

            # end of one restart: evaluate
            if use_sym:
                h_final = build_h_from_u(u)
            else:
                h_final = h
            # safety projection to remove drift
            h_final = project_capped_simplex(np.clip(h_final, 0.0, 1.0), target_sum, upper=1.0)
            c5 = eval_c5(h_final)
            if c5 < best_c5:
                best_c5 = c5
                best_h = h_final.copy()

        final_h_np = best_h
        c5_bound = best_c5
        print(f"Optimization complete. Final C5 upper bound: {c5_bound:.8f}")
        return final_h_np, float(c5_bound)


def run():
    hypers = Hyperparameters()
    optimizer = ErdosOptimizer(hypers)
    final_h_values, c5_bound = optimizer.run_optimization()

    return final_h_values, c5_bound, hypers.num_intervals


# EVOLVE-BLOCK-END
