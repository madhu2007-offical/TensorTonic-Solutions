import torch


def fit_data_power_law(
    data_sizes: torch.Tensor,
    losses: torch.Tensor,
    target_sizes: torch.Tensor,
    floor_candidates: torch.Tensor,
) -> dict:
  """
    Returns a dict: floor, coefficient, exponent, predictions (float64 tensor), rmse.
    """
  # Ensure float64 arithmetic without mutating inputs
  x = torch.log(data_sizes.to(dtype=torch.float64))
  x_centered = x - x.mean()
  denom = torch.sum(x_centered * x_centered)

  losses_64 = losses.to(dtype=torch.float64)
  min_loss = losses_64.min().item()

  best_rmse = float("inf")
  best_floor = None
  best_coeff = None
  best_exp = None

  for e_tensor in floor_candidates.to(dtype=torch.float64):
    e_val = e_tensor.item()

    # Eligible only when strictly below every observed loss
    if e_val >= min_loss:
      continue

    y = torch.log(losses_64 - e_tensor)
    y_centered = y - y.mean()

    b = torch.sum(x_centered * y_centered) / denom
    a = y.mean() - b * x.mean()

    coeff = torch.exp(a)
    exp = -b

    coeff_val = coeff.item()
    exp_val = exp.item()

    # Keep only fits with positive, finite coefficient and exponent
    if not (
        torch.isfinite(coeff)
        and torch.isfinite(exp)
        and coeff_val > 0.0
        and exp_val > 0.0
    ):
      continue

    # Evaluate RMSE on the original loss scale
    preds_obs = e_tensor + coeff * torch.pow(
        data_sizes.to(dtype=torch.float64), -exp
    )
    rmse = torch.sqrt(torch.mean((preds_obs - losses_64) ** 2))
    rmse_val = rmse.item()

    # Strict '<' preserves candidate order on exact ties
    if rmse_val < best_rmse:
      best_rmse = rmse_val
      best_floor = e_val
      best_coeff = coeff_val
      best_exp = exp_val

  # Compute predictions on target_sizes in float64 on the same device and shape
  target_64 = target_sizes.to(dtype=torch.float64)
  predictions = best_floor + best_coeff * torch.pow(target_64, -best_exp)

  return {
      "floor": float(best_floor),
      "coefficient": float(best_coeff),
      "exponent": float(best_exp),
      "rmse": float(best_rmse),
      "predictions": predictions,
  }