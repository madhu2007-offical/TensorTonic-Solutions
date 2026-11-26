import torch

def isoflop_optimal_frontier(compute_budgets: torch.Tensor, parameter_counts: torch.Tensor, terminal_losses: torch.Tensor) -> dict:
    # Work in natural-log space using float64 arithmetic.
    log_n = torch.log(parameter_counts)
    log_c = torch.log(compute_budgets)

    # Fit L(x) = a*x^2 + b*x + c independently for each compute budget.
    ones = torch.ones_like(log_n)
    design = torch.stack((log_n ** 2, log_n, ones), dim=-1)

    coefficients = torch.linalg.lstsq(
        design, terminal_losses.unsqueeze(-1)
    ).solution.squeeze(-1)

    a = coefficients[:, 0]
    b = coefficients[:, 1]
    c = coefficients[:, 2]

    # Recover the quadratic minimum.
    x_star = -b / (2.0 * a)
    optimal_parameters = torch.exp(x_star)
    optimal_tokens = compute_budgets / (6.0 * optimal_parameters)
    optimal_losses = a * x_star ** 2 + b * x_star + c

    # Fit log(N*) = log(k) + alpha * log(C).
    frontier_design = torch.stack(
        (log_c, torch.ones_like(log_c)), dim=1
    )
    frontier_coefficients = torch.linalg.lstsq(
        frontier_design, x_star.unsqueeze(-1)
    ).solution.squeeze(-1)

    frontier_exponent = frontier_coefficients[0]
    frontier_scale = torch.exp(frontier_coefficients[1])

    optima = []
    for i in range(compute_budgets.shape[0]):
        optima.append({
            "compute": float(compute_budgets[i].item()),
            "parameters": float(optimal_parameters[i].item()),
            "tokens": float(optimal_tokens[i].item()),
            "loss": float(optimal_losses[i].item())
        })

    return {
        "optima": optima,
        "frontier_scale": float(frontier_scale.item()),
        "frontier_exponent": float(frontier_exponent.item())
    }