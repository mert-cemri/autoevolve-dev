# EVOLVE-BLOCK-START
import jax
import jax.numpy as jnp
# removed unused: optax
import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize
# Improve numerical stability/accuracy of gradients and normalization
jax.config.update("jax_enable_x64", True)


@dataclass
class Hyperparameters:
    num_intervals: int = 200
    learning_rate: float = 0.02
    num_steps: int = 8000
    penalty_strength: float = 0.0
    smooth_max_temperature: float = 0.01
    use_symmetry: bool = True
    # Slightly lower iterations per temperature to offset deeper annealing + restarts
    lbfgs_maxiter: int = 300
    # Sharper temperatures tend to approximate the hard max better (extended)
    anneal_temps: tuple = (0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001)
    # Multi-start to escape local minima
    restarts: int = 3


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
        scaled_correlation = (correlation * self.dx)[: N + 1]

        m = jnp.max(scaled_correlation)
        tau = self.hypers.smooth_max_temperature
        objective_loss = m + tau * jnp.log(jnp.sum(jnp.exp((scaled_correlation - m) / tau)))

        # Optional tiny penalty in case Newton doesn't fully converge
        integral_h = jnp.sum(h) * self.dx
        constraint_loss = (integral_h - 1.0) ** 2

        total_loss = objective_loss + self.hypers.penalty_strength * constraint_loss
        return total_loss

    def run_optimization(self):
        """
        L-BFGS-B with JAX-exact gradients on an annealed smooth-max objective.
        Enforces 0<=h<=1 via sigmoid on logits and integral(h)=1 via a differentiable Newton shift.
        Uses multiple random restarts and a slightly sharper annealing to escape local minima.
        """
        N = self.hypers.num_intervals
        dx = self.dx
        base_use_sym = bool(self.hypers.use_symmetry)
        T_target = N / 2.0

        # Build JAX loss with differentiable Newton shift and FFT correlations
        def make_val_and_grad(temp: float):
            t = float(max(temp, 1e-6))
            use_sym = base_use_sym

            @jax.jit
            def loss(z_half: jnp.ndarray) -> jnp.ndarray:
                z_full = jnp.concatenate([z_half, z_half[::-1]]) if (use_sym and z_half.shape[0] != N) else z_half

                # Newton solve for scalar shift s so sum(sigmoid(z_full+s)) == T_target
                def step(i, s):
                    u = jax.nn.sigmoid(z_full + s)
                    g = jnp.sum(u) - T_target
                    gp = jnp.sum(u * (1.0 - u)) + 1e-8
                    return s - g / gp

                s0 = jnp.array(0.0, dtype=z_half.dtype)
                s_star = jax.lax.fori_loop(0, 12, step, s0)
                h = jax.nn.sigmoid(z_full + s_star)

                # Cross-correlation for nonnegative lags via zero-padding + FFT
                j = 1.0 - h
                a = jnp.pad(h, (0, N))
                b = jnp.pad(j, (0, N))
                corr = jnp.fft.ifft(jnp.fft.fft(a) * jnp.conj(jnp.fft.fft(b))).real[: N + 1] * dx

                # Smooth max (log-sum-exp)
                m = jnp.max(corr)
                return m + t * jnp.log(jnp.sum(jnp.exp((corr - m) / t)))

            val_and_grad = jax.jit(jax.value_and_grad(loss))

            def f_val(x_np):
                v, _ = val_and_grad(jnp.asarray(x_np))
                return float(v)

            def f_grad(x_np):
                _, g = val_and_grad(jnp.asarray(x_np))
                return np.array(g, dtype=np.float64)

            return f_val, f_grad

        # Helper to build final h and evaluate true C5 from optimized z
        def build_and_eval(z_opt: np.ndarray, use_sym: bool):
            z_half = jnp.asarray(z_opt)
            z_full = jnp.concatenate([z_half, z_half[::-1]]) if (use_sym and z_half.shape[0] != N) else z_half

            def newton_s(zv):
                def step(i, s):
                    u = jax.nn.sigmoid(zv + s)
                    g = jnp.sum(u) - T_target
                    gp = jnp.sum(u * (1.0 - u)) + 1e-8
                    return s - g / gp
                return jax.lax.fori_loop(0, 16, step, jnp.array(0.0, dtype=zv.dtype))

            s_final = newton_s(z_full)
            final_h = jax.nn.sigmoid(z_full + s_final)

            h_np0 = np.array(final_h, dtype=np.float64)

            # Safety: enforce exact integral(h)=1 via a scalar bias in logit space (robust Newton)
            def normalize_integral(h_arr: np.ndarray) -> np.ndarray:
                eps = 1e-12
                x = np.clip(h_arr, eps, 1.0 - eps)
                logits = np.log(x) - np.log(1.0 - x)
                T = N / 2.0
                b = 0.0
                for _ in range(30):
                    u = 1.0 / (1.0 + np.exp(-(logits + b)))
                    g = float(u.sum() - T)
                    if abs(g) < 1e-14:
                        break
                    gp = float(np.sum(u * (1.0 - u)) + 1e-16)
                    b -= g / gp
                return 1.0 / (1.0 + np.exp(-(logits + b)))

            h_np = normalize_integral(h_np0)

            # Direct evaluation of C5
            j_np = 1.0 - h_np
            max_val = 0.0
            for k in range(N + 1):
                s_val = float(np.dot(h_np[: N - k], j_np[k:]))
                if s_val > max_val:
                    max_val = s_val
            c5_direct = max_val * dx

            # Also evaluate via FFT and take the larger to avoid any under-reporting
            h_pad = np.pad(h_np, (0, N))
            j_pad = np.pad(1.0 - h_np, (0, N))
            corr_fft = np.fft.fft(h_pad) * np.conj(np.fft.fft(j_pad))
            corr = np.fft.ifft(corr_fft).real[: N + 1]
            c5_fft = float(np.max(corr) * dx)

            c5_bound = max(c5_direct, c5_fft)
            return h_np, float(c5_bound)

        # Multi-start annealed L-BFGS-B; keep the best C5 bound
        schedule = tuple(getattr(self.hypers, "anneal_temps", (self.hypers.smooth_max_temperature,)))
        restarts = int(getattr(self.hypers, "restarts", 1))
        best_c5 = float("inf")
        best_h = None

        base_key = jax.random.PRNGKey(42)
        keys = jax.random.split(base_key, max(1, restarts))
        for ridx, rng_key in enumerate(keys):
            use_sym = base_use_sym
            nvar = N // 2 if use_sym else N
            z = np.array(jax.random.normal(rng_key, (nvar,)), dtype=np.float64)

            for temp in schedule:
                f_val, f_grad = make_val_and_grad(float(temp))
                res = minimize(
                    f_val,
                    z,
                    method="L-BFGS-B",
                    jac=f_grad,
                    options=dict(maxiter=int(getattr(self.hypers, "lbfgs_maxiter", 300)), ftol=1e-12, gtol=1e-8),
                )
                z = np.asarray(res.x, dtype=np.float64)

            h_np, c5_val = build_and_eval(z, use_sym)
            if c5_val < best_c5:
                best_c5 = c5_val
                best_h = h_np

        integral_final = float(best_h.sum() * dx)
        print(f"L-BFGS-B annealing complete (best of {restarts} restarts). Final integral: {integral_final:.6f}. Final C5 upper bound: {best_c5:.8f}")
        return best_h, best_c5


def run():
    hypers = Hyperparameters()
    optimizer = ErdosOptimizer(hypers)
    final_h_values, c5_bound = optimizer.run_optimization()

    return final_h_values, c5_bound, hypers.num_intervals


# EVOLVE-BLOCK-END
