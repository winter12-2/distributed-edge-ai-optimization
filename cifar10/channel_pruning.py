"""Compact CIFAR-10 channels and save or restore pruned model checkpoints."""

from contextlib import contextmanager
from io import BytesIO

import torch
from torch import nn

if __package__:
    from .baseline_cifar10 import CIFAR10CNN, CIFAR10_WIDTHS
else:
    from baseline_cifar10 import CIFAR10CNN, CIFAR10_WIDTHS


# Indices of Conv2d modules within CIFAR10CNN.features. BN and ReLU follow each.
CONVOLUTIONS = (0, 4, 8, 11)
FEATURE_SIDES = (32, 16, 8, 8)
MIN_CHANNELS = 16


def model_cost(widths):
    inputs = (3, *widths[:-1])
    kernels = [9 * n_in * n_out for n_in, n_out in zip(inputs, widths)]
    head_weights = widths[-1] * 16 * 10
    parameters = sum(kernels) + 2 * sum(widths) + head_weights + 10
    macs = sum(k * side**2 for k, side in zip(kernels, FEATURE_SIDES)) + head_weights
    return {"parameters": parameters, "conv_linear_macs": macs}


def channel_ranking(model, method):
    ranking = []
    for index in CONVOLUTIONS:
        if method == "l1":
            score = model.features[index].weight.detach().abs().flatten(1).sum(dim=1)
        else:
            score = model.features[index + 1].weight.detach().abs()
        ranking.append(score.argsort(descending=True, stable=True).cpu())
    return ranking


def retained_channels(ranking, widths):
    return [order[:width].sort().values for order, width in zip(ranking, widths)]


def compact_uniform(model, amount):
    widths = tuple(max(MIN_CHANNELS, width - round(width * amount)) for width in CIFAR10_WIDTHS)
    retained = retained_channels(channel_ranking(model, "gamma"), widths)
    return compact_model(model, retained), widths


@torch.no_grad()
def compact_model(model, retained):
    """Copy the selected channels into an ordinary, smaller dense network."""
    device = model.classifier.weight.device
    compact = CIFAR10CNN(widths=tuple(len(keep) for keep in retained))
    compact.to(device=device, memory_format=torch.channels_last)
    previous = torch.arange(3, device=device)
    for index, keep in zip(CONVOLUTIONS, retained):
        keep = keep.to(device)
        source_conv = model.features[index]
        compact.features[index].weight.copy_(
            source_conv.weight.index_select(0, keep).index_select(1, previous)
        )
        source_bn = model.features[index + 1]
        target_bn = compact.features[index + 1]
        for field in ("weight", "bias", "running_mean", "running_var"):
            getattr(target_bn, field).copy_(getattr(source_bn, field).index_select(0, keep))
        target_bn.num_batches_tracked.copy_(source_bn.num_batches_tracked)
        previous = keep
    columns = (previous[:, None] * 16 + torch.arange(16, device=device)).flatten()
    compact.classifier.weight.copy_(model.classifier.weight.index_select(1, columns))
    compact.classifier.bias.copy_(model.classifier.bias)
    return compact.eval()


@contextmanager
def activation_masks(model, retained):
    """Mask after BatchNorm and ReLU so removed channels contribute zero."""
    hooks = []
    try:
        for index, keep in zip(CONVOLUTIONS, retained):
            conv = model.features[index]
            if keep.numel() == conv.out_channels:
                continue
            mask = conv.weight.new_zeros(conv.out_channels)
            mask[keep] = 1
            mask = mask.view(1, -1, 1, 1)
            hooks.append(model.features[index + 2].register_forward_hook(
                lambda _module, _inputs, output, mask=mask: output * mask
            ))
        yield
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def verify_compaction(model, compact, retained, examples):
    model.eval()
    with activation_masks(model, retained):
        expected = model(examples)
    torch.testing.assert_close(compact(examples), expected, atol=1e-4, rtol=1e-4)
    expected_count = model_cost(tuple(map(len, retained)))["parameters"]
    assert sum(parameter.numel() for parameter in compact.parameters()) == expected_count


def artifact_bytes(model, widths):
    state = model.state_dict()
    for key, tensor in state.items():
        state[key] = tensor.cpu()
    with BytesIO() as buffer:
        torch.save({"widths": list(widths), "format": "fp32", "state_dict": state}, buffer)
        return buffer.tell()


def load_artifact(path, *, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = CIFAR10CNN(widths=payload["widths"]).to(memory_format=torch.channels_last).eval()
    if payload["format"] == "dynamic_int8":
        if torch.device(device).type != "cpu":
            raise ValueError("Dynamic INT8 checkpoints require CPU inference.")
        model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    state = payload["state_dict"]
    if payload["format"] == "csr":
        shapes = model.state_dict()
        for key, value in state.items():
            if value.layout == torch.sparse_csr:
                state[key] = value.to_dense().reshape(shapes[key].shape)
    model.load_state_dict(state)
    return model.to(device).eval()


def export(model, widths, path, example, *, encoding="fp32"):
    model = model.cpu().eval()
    state = model.state_dict()
    if encoding == "csr":
        # Encode only matrices where values and 32-bit indices beat dense storage.
        for key, tensor in list(state.items()):
            if tensor.ndim != 2 and tensor.ndim != 4:
                continue
            matrix = tensor.reshape(tensor.size(0), -1)
            entries = matrix.count_nonzero().item()
            if entries * 8 + (matrix.size(0) + 1) * 4 >= matrix.numel() * 4:
                continue
            sparse = matrix.to_sparse_csr()
            state[key] = torch.sparse_csr_tensor(
                sparse.crow_indices().int(), sparse.col_indices().int(), sparse.values(),
                size=sparse.shape, check_invariants=True,
            )
        # Convolution tensors are flattened in CSR and restored on load.
    with path.open("wb") as handle:
        torch.save({"widths": list(widths), "format": encoding, "state_dict": state}, handle)
    restored = load_artifact(path)
    with torch.inference_mode():
        torch.testing.assert_close(restored(example.cpu()), model(example.cpu()))
    return restored, {"file": path.name, "bytes": path.stat().st_size}
