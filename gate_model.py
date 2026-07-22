"""
Shared perceptron definition + logic-gate datasets.
Both train.py and app.py import from here so the model architecture
can never drift out of sync between training and inference.
"""

import torch
import torch.nn as nn

GATES = {
    "AND": torch.tensor([[0.], [0.], [0.], [1.]]),
    "OR":  torch.tensor([[0.], [1.], [1.], [1.]]),
}

INPUTS = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])


def build_model(seed: int = 0) -> nn.Sequential:
    """Single-layer perceptron: Linear(2,1) -> Sigmoid."""
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, 1),
        nn.Sigmoid(),
    )


def train_model(gate: str, epochs: int = 1000, lr: float = 0.1, seed: int = 0):
    """
    Trains a fresh perceptron on the chosen gate.
    Returns (model, list_of_losses) so callers can plot convergence.
    """
    if gate not in GATES:
        raise ValueError(f"Unknown gate '{gate}'. Choose from {list(GATES)}.")

    x = INPUTS
    y = GATES[gate]

    model = build_model(seed=seed)
    criterion = nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    losses = []
    for _ in range(epochs):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return model, losses


def get_weights_bias(model: nn.Sequential):
    """Returns (w1, w2, b) as plain Python floats."""
    linear = model[0]
    w1, w2 = linear.weight.detach().numpy().flatten()
    b = linear.bias.detach().numpy().flatten()[0]
    return float(w1), float(w2), float(b)
