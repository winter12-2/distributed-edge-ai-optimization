"""Training and metrics shared by the federated communication simulations."""

import torch
from torch import nn, optim


def train_local(model, loader, *, device, epochs, learning_rate):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    return model.state_dict()


def prune_and_quantize_weights(state_dict, *, amount, prune, quantize):
    """Prune first, then quantize — combined compression for transmission."""
    pruned = prune(state_dict, amount=amount)
    return quantize(pruned)


def average_quantized_weights(quantized_list, *, dequantize, average):
    float_weights = [dequantize(q) for q in quantized_list]
    return average(float_weights)


def sparsity_of_state_dict(state_dict):
    """Return the fraction of weight values that are zero."""
    total = 0
    zeroed = 0
    for key, tensor in state_dict.items():
        if "weight" in key:
            total += tensor.numel()
            zeroed += (tensor == 0).sum().item()
    return zeroed / total if total > 0 else 0.0


def evaluate(model, loader, *, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            _, predicted = torch.max(model(images), 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total


def model_parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def communication_cost_mb(parameter_count, clients, bytes_per_param):
    """Estimate upload and download size per round in MiB."""
    return (2 * parameter_count * clients * bytes_per_param) / (1024 * 1024)


def effective_bytes_per_param(sparsity, bytes_per_param):
    """
    Effective bytes accounting for sparsity (assumes sparse encoding
    saves storage for zero weights — conservative 1-bit mask overhead ignored).
    """
    return bytes_per_param * (1.0 - sparsity)
