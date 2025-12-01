# EVOLVE-BLOCK-START
import jax
import jax.numpy as jnp
import optax
import numpy as np
from dataclasses import dataclass


@dataclass
class Hyperparameters:
    num_intervals: int = 200
    learning_rate: float = 0.02
    num_steps: int = 8000
    penalty_strength: float = 0.0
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
        # Warm start with smooth-max, then refine with hard max (argmax subgradient)
        optimizer = optax.adam(self.hypers.learning_rate)
        key = jax.random.PRNGKey(42)
        size = (self.hypers.num_intervals // 2 if self.hypers.use_symmetry else self.hypers.num_intervals,)
        latent_h_values = jax.random.normal(key, size)
        opt_state = optimizer.init(latent_h_values)

        @jax.jit
        def train_step(latent_h_values, opt_state):
            loss, grads = jax.value_and_grad(self._objective_fn)(latent_h_values)
            updates, opt_state = optimizer.update(grads, opt_state)
            latent_h_values = optax.apply_updates(latent_h_values, updates)
            return latent_h_values, opt_state, loss

        for _ in range(self.hypers.num_steps):
            latent_h_values, opt_state, _ = train_step(latent_h_values, opt_state)

        # Refinement with hard max objective
        ref_optimizer = optax.adam(0.005)
        ref_state = ref_optimizer.init(latent_h_values)

        @jax.jit
        def train_step_hard(latent_h_values, ref_state):
            loss, grads = jax.value_and_grad(self._objective_hard_fn)(latent_h_values)
            updates, ref_state = ref_optimizer.update(grads, ref_state)
            latent_h_values = optax.apply_updates(latent_h_values, updates)
            return latent_h_values, ref_state, loss

        for _ in range(2000):
            latent_h_values, ref_state, _ = train_step_hard(latent_h_values, ref_state)

        # Build final h with symmetry and calibrated shift
        N = self.hypers.num_intervals
        if self.hypers.use_symmetry and latent_h_values.shape[0] != N:
            z = jnp.concatenate([latent_h_values, latent_h_values[::-1]])
        else:
            z = latent_h_values
        T = N / 2.0
        s = 0.0
        for _ in range(12):
            u = jax.nn.sigmoid(z + s)
            g = jnp.sum(u) - T
            gp = jnp.sum(u * (1.0 - u)) + 1e-8
            s = s - g / gp
        final_h = jax.nn.sigmoid(z + s)

        # Exact evaluation over nonnegative integer shifts
        h_np = np.array(final_h, dtype=np.float64)
        j_np = 1.0 - h_np
        Np = int(N)
        max_val = 0.0
        for k in range(Np + 1):
            s_val = float(np.dot(h_np[: Np - k], j_np[k:]))
            if s_val > max_val:
                max_val = s_val
        c5_bound = max_val * self.dx

        integral_final = float(h_np.sum() * self.dx)
        print(f"Optimization complete. Final integral: {integral_final:.6f}. Final C5 upper bound: {c5_bound:.8f}")
        return h_np, float(c5_bound)


def run():
    hypers = Hyperparameters()
    optimizer = ErdosOptimizer(hypers)
    final_h_values, c5_bound = optimizer.run_optimization()

    return final_h_values, c5_bound, hypers.num_intervals


# EVOLVE-BLOCK-END
