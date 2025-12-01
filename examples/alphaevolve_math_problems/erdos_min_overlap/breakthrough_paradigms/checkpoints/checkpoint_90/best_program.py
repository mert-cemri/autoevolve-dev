# EVOLVE-BLOCK-START
import jax
import jax.numpy as jnp
import optax
import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize


@dataclass
class Hyperparameters:
    num_intervals: int = 200
    learning_rate: float = 0.02
    num_steps: int = 8000
    penalty_strength: float = 0.0
    smooth_max_temperature: float = 0.01
    use_symmetry: bool = True
    # New: quasi-Newton settings and annealing schedule for softmax temperature
    lbfgs_maxiter: int = 400
    anneal_temps: tuple = (0.02, 0.01, 0.005, 0.002, 0.001)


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
        Smooth-max objective with symmetry and exact integral via Newton's method on a scalar shift.
        """
        N = self.hypers.num_intervals
        # Symmetric parameterization
        if self.hypers.use_symmetry and latent_h_values.shape[0] != N:
            z = jnp.concatenate([latent_h_values, latent_h_values[::-1]])
        else:
            z = latent_h_values

        # Calibrate scalar shift so that integral equals 1 (sum equals N/2)
        T = N / 2.0
        s = 0.0
        for _ in range(10):
            u = jax.nn.sigmoid(z + s)
            g = jnp.sum(u) - T
            gp = jnp.sum(u * (1.0 - u)) + 1e-8
            s = s - g / gp
        h = jax.nn.sigmoid(z + s)

        # Correlation via FFT; consider only nonnegative shifts k in [0, 2]
        j = 1.0 - h
        h_padded = jnp.pad(h, (0, N))
        j_padded = jnp.pad(j, (0, N))
        corr_fft = jnp.fft.fft(h_padded) * jnp.conj(jnp.fft.fft(j_padded))
        correlation = jnp.fft.ifft(corr_fft).real
        scaled_correlation = (correlation * self.dx)[: N + 1]

        # Smooth maximum for better gradients
        tau = self.hypers.smooth_max_temperature
        m = jnp.max(scaled_correlation)
        objective_loss = m + tau * jnp.log(jnp.sum(jnp.exp((scaled_correlation - m) / tau)))

        # Optional tiny penalty
        integral_h = jnp.sum(h) * self.dx
        constraint_loss = (integral_h - 1.0) ** 2

        return objective_loss + self.hypers.penalty_strength * constraint_loss

    def _objective_hard_fn(self, latent_h_values: jnp.ndarray) -> jnp.ndarray:
        N = self.hypers.num_intervals
        if self.hypers.use_symmetry and latent_h_values.shape[0] != N:
            z = jnp.concatenate([latent_h_values, latent_h_values[::-1]])
        else:
            z = latent_h_values
        T = N / 2.0
        s = 0.0
        for _ in range(10):
            u = jax.nn.sigmoid(z + s)
            g = jnp.sum(u) - T
            gp = jnp.sum(u * (1.0 - u)) + 1e-8
            s = s - g / gp
        h = jax.nn.sigmoid(z + s)
        j = 1.0 - h
        h_padded = jnp.pad(h, (0, N))
        j_padded = jnp.pad(j, (0, N))
        corr_fft = jnp.fft.fft(h_padded) * jnp.conj(jnp.fft.fft(j_padded))
        correlation = jnp.fft.ifft(corr_fft).real
        valid_corr = (correlation * self.dx)[: N + 1]
        return jnp.max(valid_corr)

    def run_optimization(self):
        """
        Quasi-Newton (L-BFGS-B) optimization with exact JAX gradients on a smooth softmax objective.
        We enforce 0<=h<=1 via sigmoid on logits and integral(h)=1 exactly via a differentiable Newton shift.
        Temperature is annealed from coarse to sharp to approximate the true max more closely.
        """
        N = self.hypers.num_intervals
        dx = self.dx
        use_sym = self.hypers.use_symmetry
        T_target = N / 2.0

        # Build JAX loss with differentiable Newton shift and FFT correlations
        def make_val_and_grad(temp: float):
            t = float(max(temp, 1e-6))
            @jax.jit
            def loss(z_half: jnp.ndarray) -> jnp.ndarray:
                # Symmetry doubling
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

                # Linear cross-correlation for nonnegative shifts via zero-padding and FFT
                j = 1.0 - h
                h_pad = jnp.pad(h, (0, N))
                j_pad = jnp.pad(j, (0, N))
                corr_fft = jnp.fft.fft(h_pad) * jnp.conj(jnp.fft.fft(j_pad))
                corr = jnp.fft.ifft(corr_fft).real[: N + 1] * dx

                # Smooth max (log-sum-exp) for stable gradients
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

        # Initialize latent variables (half-size if symmetry)
        rng_key = jax.random.PRNGKey(42)
        nvar = N // 2 if use_sym else N
        z = np.array(jax.random.normal(rng_key, (nvar,)), dtype=np.float64)

        # Annealed L-BFGS-B
        for temp in self.hypers.anneal_temps:
            f_val, f_grad = make_val_and_grad(temp)
            res = minimize(
                f_val,
                z,
                method="L-BFGS-B",
                jac=f_grad,
                options=dict(maxiter=int(self.hypers.lbfgs_maxiter), ftol=1e-12, gtol=1e-8),
            )
            z = np.asarray(res.x, dtype=np.float64)

        # Build final h with symmetry and calibrated shift using the same Newton iteration
        z_half = jnp.asarray(z)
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

        # Exact evaluation over nonnegative integer shifts
        h_np = np.array(final_h, dtype=np.float64)
        j_np = 1.0 - h_np
        max_val = 0.0
        for k in range(N + 1):
            s_val = float(np.dot(h_np[: N - k], j_np[k:]))
            if s_val > max_val:
                max_val = s_val
        c5_bound = max_val * self.dx

        integral_final = float(h_np.sum() * self.dx)
        print(f"L-BFGS-B annealing complete. Final integral: {integral_final:.6f}. Final C5 upper bound: {c5_bound:.8f}")
        return h_np, float(c5_bound)


def run():
    hypers = Hyperparameters()
    optimizer = ErdosOptimizer(hypers)
    final_h_values, c5_bound = optimizer.run_optimization()

    return final_h_values, c5_bound, hypers.num_intervals


# EVOLVE-BLOCK-END
