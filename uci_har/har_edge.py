"""HAR inference exports, host benchmarks, and physical channel pruning."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from har_model import RungA, WideCNN


def classifier_int8(model, backend):
    torch.backends.quantized.engine = backend
    return torch.ao.quantization.quantize_dynamic(model.eval(), {nn.Linear}, dtype=torch.qint8)


def load_export(path):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("architecture") == "WideCNN":
        model = WideCNN(artifact.get("widths", (32, 64, 96))).eval()
    else:
        model = RungA().eval()
    if artifact["quantized_backend"]:
        model = classifier_int8(model, artifact["quantized_backend"])
    model.load_state_dict(artifact["state_dict"])
    return model.eval()


def save_export(path, model, backend=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {"state_dict": model.state_dict(), "quantized_backend": backend}
    if isinstance(model, WideCNN):
        artifact["architecture"] = "WideCNN"
        widths = [layer.out_channels for layer in model.features if isinstance(layer, nn.Conv1d)]
        if widths != [32, 64, 96]:
            artifact["widths"] = widths
    torch.save(artifact, path)


@torch.no_grad()
def prune_wide(model, keep_ratio, check_inputs):
    """Retain the largest absolute BN scales in each stage, in channel order."""
    if not 0 < keep_ratio <= 1:
        raise ValueError("Expected a keep ratio in (0, 1]")
    masked = deepcopy(model).eval()
    selected = []
    for bn in masked.features:
        if isinstance(bn, nn.BatchNorm1d):
            count = max(8, round(bn.num_features * keep_ratio))
            order = bn.weight.abs().argsort(descending=True, stable=True)
            selected.append(order[:count].sort().values)
            # Zero both affine terms so discarded channels stay zero after ReLU.
            bn.weight[order[count:]] = 0
            bn.bias[order[count:]] = 0

    compact = WideCNN([len(indices) for indices in selected]).eval()
    inputs = torch.arange(model.features[0].in_channels)
    stage = 0
    for source, target in zip(model.features, compact.features, strict=True):
        if isinstance(source, nn.Conv1d):
            outputs = selected[stage]
            target.weight.copy_(source.weight[outputs][:, inputs])
            target.bias.copy_(source.bias[outputs])
            inputs = outputs
        elif isinstance(source, nn.BatchNorm1d):
            for key, tensor in source.state_dict().items():
                getattr(target, key).copy_(tensor[inputs] if tensor.ndim else tensor)
            stage += 1
    head = model.classifier
    weights = head.weight.view(head.out_features, len(model.features[-2].weight), -1)
    compact.classifier.weight.copy_(weights[:, inputs].flatten(1))
    compact.classifier.bias.copy_(head.bias)
    expected, actual = masked(check_inputs), compact(check_inputs)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    return compact, [indices.tolist() for indices in selected], (actual - expected).abs().max().item()


@torch.inference_mode()
def prune_second_layer(model, keep, check_inputs):
    """Slice the second convolution and the contiguous classifier columns it feeds."""
    first, second = model.features[0], model.features[3]
    width = second.out_channels
    if not 1 <= keep <= width:
        raise ValueError(f"Expected 1 to {width} channels to keep, got {keep}")
    scores = second.weight.abs().sum(dim=(1, 2))
    selected = scores.argsort(descending=True, stable=True)[:keep].sort().values
    compact = RungA(c1=first.out_channels, c2=keep).eval()
    compact.features[0].load_state_dict(first.state_dict())
    compact.features[3].weight.copy_(second.weight[selected])
    compact.features[3].bias.copy_(second.bias[selected])
    weights = model.classifier.weight.reshape(model.classifier.out_features, width, -1)
    compact.classifier.weight.copy_(weights[:, selected].flatten(1))
    compact.classifier.bias.copy_(model.classifier.bias)

    features = model.features(check_inputs)
    masked = torch.zeros_like(features)
    masked[:, selected] = features[:, selected]
    expected = model.classifier(masked.flatten(1))
    actual = compact(check_inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    return compact, selected.tolist(), (actual - expected).abs().max().item()


def mac_counts(model, length):
    counts = {}
    for index, layer in enumerate(model.features):
        if isinstance(layer, nn.Conv1d):
            counts[f"features.{index}"] = layer.weight.numel() * length
        elif isinstance(layer, nn.MaxPool1d):
            length //= layer.stride
    counts["classifier"] = model.classifier.weight.numel()
    return counts


def upload_estimate(model, uploaders):
    # Match cifar10/run_federated.py: one FP32 scale per INT8 update tensor.
    parameters = list(model.parameters())
    count = sum(parameter.numel() for parameter in parameters)
    metadata = 4 * len(parameters)
    return {
        "uploaders": uploaders,
        "parameters": count,
        "update_tensors": len(parameters),
        "int8_metadata_bytes_per_uploader": metadata,
        "fp32_bytes_per_round": uploaders * 4 * count,
        "int8_bytes_per_round": uploaders * (count + metadata),
    }


@torch.inference_mode()
def benchmark(path, model, length, warmup, timings, ram_forwards, threads):
    inputs = torch.zeros((1, 9, length))
    for _ in range(warmup):
        model(inputs)
    elapsed_ms = []
    for _ in range(timings):
        start = time.perf_counter_ns()
        model(inputs)
        elapsed_ms.append((time.perf_counter_ns() - start) / 1e6)
    profiler = Path(__file__).resolve().parents[1] / "measure_inference_ram.py"
    process = subprocess.run(
        [
            sys.executable, str(profiler), "--dataset", "uci_har", "--worker", str(path),
            "--iterations", str(ram_forwards), "--threads", str(threads),
        ],
        check=True, capture_output=True, text=True,
    )
    ram = json.loads(process.stdout)
    return {
        "latency_median_ms": float(np.median(elapsed_ms)),
        "latency_p95_ms": float(np.percentile(elapsed_ms, 95)),
        "rss_before_inference_mib": ram["rss_before_inference_mib"],
        "peak_rss_during_inference_mib": ram["peak_rss_during_inference_mib"],
        "peak_increase_mib": ram["peak_increase_mib"],
    }
