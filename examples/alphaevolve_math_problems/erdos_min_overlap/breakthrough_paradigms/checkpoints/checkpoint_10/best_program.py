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
    learning_rate: float = 0.005
    num_steps: int = 20000
    penalty_strength: float = 0.0
    smooth_max_temperature: float = 0.02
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
        optimizer = optax.adam(self.hypers.learning_rate)

        key = jax.random.PRNGKey(42)
        latent_h_values = jax.random.normal(
            key,
            (self.hypers.num_intervals // 2 if self.hypers.use_symmetry else self.hypers.num_intervals,),
        )

        opt_state = optimizer.init(latent_h_values)

        @jax.jit
        def train_step(latent_h_values, opt_state):
            loss, grads = jax.value_and_grad(self._objective_fn)(latent_h_values)
            updates, opt_state = optimizer.update(grads, opt_state)
            latent_h_values = optax.apply_updates(latent_h_values, updates)
            return latent_h_values, opt_state, loss

        print(f"Optimizing a step function with {self.hypers.num_intervals} intervals...")
        for step in tqdm.tqdm(range(self.hypers.num_steps), desc="Optimizing"):
            latent_h_values, opt_state, loss = train_step(latent_h_values, opt_state)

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

        # Re-calculate final objective loss without the penalty for the report
        j = 1.0 - final_h
        h_padded = jnp.pad(final_h, (0, N))
        j_padded = jnp.pad(j, (0, N))
        corr_fft = jnp.fft.fft(h_padded) * jnp.conj(jnp.fft.fft(j_padded))
        correlation = jnp.fft.ifft(corr_fft).real
        c5_bound = jnp.max(correlation * self.dx)

        print(f"Optimization complete. Final C5 upper bound: {c5_bound:.8f}")
        return np.array(final_h), float(c5_bound)


def run():
    hypers = Hyperparameters()
    optimizer = ErdosOptimizer(hypers)
    final_h_values, c5_bound = optimizer.run_optimization()

    return final_h_values, c5_bound, hypers.num_intervals


# EVOLVE-BLOCK-END
