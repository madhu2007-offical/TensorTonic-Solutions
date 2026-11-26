import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    W = [w.clone() for w in weights]
    b = [bias.clone() for bias in biases]

    loss_history = []

    for _ in range(steps):
        H = inputs
        activations = [H]
        pre_activations = []

        # Forward pass
        for weight, bias in zip(W, b):
            Z = H @ weight.T + bias
            pre_activations.append(Z)
            H = torch.tanh(Z)
            activations.append(H)

        predictions = H.squeeze(-1)
        loss = torch.sum((predictions - targets) ** 2)

        loss_history.append(loss.clone())

        if inputs.shape[0] == 0:
            continue

        # Backward pass: manually calculate gradients
        dH = 2 * (predictions - targets).unsqueeze(1)

        grad_W = [None] * len(W)
        grad_b = [None] * len(b)

        for l in range(len(W) - 1, -1, -1):
            dZ = dH * (1 - activations[l + 1] ** 2)

            grad_W[l] = dZ.T @ activations[l]
            grad_b[l] = dZ.sum(dim=0)

            dH = dZ @ W[l]

        # Simultaneous parameter updates
        W = [w - learning_rate * gw for w, gw in zip(W, grad_W)]
        b = [bias - learning_rate * gb for bias, gb in zip(b, grad_b)]

    # Final forward pass
    H = inputs

    for weight, bias in zip(W, b):
        H = torch.tanh(H @ weight.T + bias)

    predictions = H.squeeze(-1)
    final_loss = torch.sum((predictions - targets) ** 2)

    return predictions, final_loss, W, b, loss_history