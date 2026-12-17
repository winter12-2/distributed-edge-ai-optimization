"""HAR inference exports, host benchmarks, and Rung A channel pruning."""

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
    model = WideCNN().eval() if artifact.get("architecture") == "WideCNN" else RungA().eval()
    if artifact["quantized_backend"]:
        model = classifier_int8(model, artifact["quantized_backend"])
    model.load_state_dict(artifact["state_dict"])
    return model.eval()


def save_export(path, model, backend=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {"state_dict": model.state_dict(), "quantized_backend": backend}
    if isinstance(model, WideCNN):
        artifact["architecture"] = "WideCNN"
    torch.save(artifact, path)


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
