import jax
import jax.numpy as jnp


def mixed_precision_step(
    params: dict,
    x: jax.Array,
    y: jax.Array,
    loss_scale: jax.Array,
    good_steps: jax.Array,
    lr: jax.Array,
    growth_interval: int,
) -> dict:
    """
    Returns a dict with the unscaled float32 loss, the updated float32 params,
    the new loss_scale, the new int32 good_steps and the bool grads_finite flag.
    """
    loss_scale = jnp.asarray(loss_scale, dtype=jnp.float32)
    lr = jnp.asarray(lr, dtype=jnp.float32)
    good_steps = jnp.asarray(good_steps, dtype=jnp.int32)

    def scaled_loss_fn(p):
        w_bf16 = p["w"].astype(jnp.bfloat16)
        b_bf16 = p["b"].astype(jnp.bfloat16)
        x_bf16 = x.astype(jnp.bfloat16)

        y_hat_bf16 = x_bf16 @ w_bf16 + b_bf16
        y_hat = y_hat_bf16.astype(jnp.float32)

        unscaled_loss = jnp.mean(jnp.square(y_hat - y))
        scaled_loss = unscaled_loss * loss_scale
        return scaled_loss, unscaled_loss

    (_, loss), scaled_grads = jax.value_and_grad(scaled_loss_fn, has_aux=True)(params)

    # Unscale gradients back to float32 scale
    grads = jax.tree.map(lambda g: g / loss_scale, scaled_grads)

    # Check if every entry in both w and b gradients is finite
    grads_finite = jnp.all(jnp.isfinite(grads["w"])) & jnp.all(jnp.isfinite(grads["b"]))

    # Candidate updates when gradients are finite
    updated_params = jax.tree.map(lambda p, g: (p - lr * g).astype(jnp.float32), params, grads)
    next_good = good_steps + jnp.int32(1)
    reached_interval = next_good >= growth_interval

    finite_loss_scale = jnp.where(reached_interval, loss_scale * jnp.float32(2.0), loss_scale)
    finite_good_steps = jnp.where(reached_interval, jnp.int32(0), next_good)

    # Candidate updates when any gradient entry is non-finite
    nonfinite_loss_scale = jnp.maximum(loss_scale * jnp.float32(0.5), jnp.float32(1.0))
    nonfinite_good_steps = jnp.int32(0)

    # Select final outputs using traced operations
    final_params = jax.tree.map(
        lambda p_new, p_old: jnp.where(grads_finite, p_new, p_old),
        updated_params,
        params,
    )
    final_loss_scale = jnp.where(grads_finite, finite_loss_scale, nonfinite_loss_scale).astype(jnp.float32)
    final_good_steps = jnp.where(grads_finite, finite_good_steps, nonfinite_good_steps).astype(jnp.int32)

    return {
        "loss": loss.astype(jnp.float32),
        "params": final_params,
        "loss_scale": final_loss_scale,
        "good_steps": final_good_steps,
        "grads_finite": grads_finite.astype(jnp.bool_),
    }