"""Shared evaluation, fine-tuning, and export for CPU compression experiments."""

import argparse
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn.utils import prune
from torch.utils.data import DataLoader, Dataset


BATCH_SIZE = 64
FINE_TUNE_EPOCHS = 2
FINE_TUNE_LR = 0.0005


@dataclass(frozen=True)
class CompressionBenchmark:
    name: str
    checkpoint: Path
    load_model: Callable[[Path], nn.Module]
    dataset: Callable[[bool], Dataset]
    prune_channels: Callable[[nn.Module, float], tuple[nn.Module, tuple[int, ...] | None]]
    full_widths: tuple[int, ...] = ()

    @property
    def provenance(self):
        return {"source_checkpoint": self.checkpoint.name} if self.full_widths else {}


def make_loaders(benchmark, *, train, seed=None):
    train_loader = None
    if train:
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        train_loader = DataLoader(
            benchmark.dataset(True), batch_size=BATCH_SIZE, shuffle=True, generator=generator,
        )
    return train_loader, DataLoader(benchmark.dataset(False), batch_size=BATCH_SIZE)


def quantize_classifier(model):
    return torch.ao.quantization.quantize_dynamic(model.eval(), {nn.Linear}, dtype=torch.qint8)


def prune_unstructured(model, amount):
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(layer, "weight", amount=amount, importance_scores=layer.weight.detach().contiguous())


def remove_masks(model):
    for layer in model.modules():
        if hasattr(layer, "weight_mask") and hasattr(layer, "weight_orig"):
            prune.remove(layer, "weight")


def fine_tune(model, loader):
    optimizer = torch.optim.Adam(model.parameters(), lr=FINE_TUNE_LR)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(FINE_TUNE_EPOCHS):
        running_loss = 0.0
        for images, labels in loader:
            scores = model(images)
            loss = criterion(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"  Fine-tune epoch {epoch + 1}/{FINE_TUNE_EPOCHS}, loss {running_loss / len(loader):.4f}", flush=True)


def evaluate(model, loader):
    model.eval()
    loss, correct, examples = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()
    start = perf_counter()
    with torch.no_grad():
        for images, labels in loader:
            scores = model(images)
            loss += criterion(scores, labels).item()
            correct += (scores.argmax(1) == labels).sum().item()
            examples += labels.size(0)
    elapsed = perf_counter() - start
    return loss / len(loader), 100 * correct / examples, elapsed * 1000 / examples


def save_checkpoint(model, path, widths=None):
    state = model.state_dict()
    if widths is not None:
        state = {"widths": list(widths), "format": "fp32", "state_dict": state}
    torch.save(state, path)
    return round(path.stat().st_size / (1024 * 1024), 4)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def sparsity_percent(model):
    weights = [parameter for name, parameter in model.named_parameters() if "weight" in name]
    total = sum(weight.numel() for weight in weights)
    zeros = sum((weight == 0).sum().item() for weight in weights)
    return round(100 * zeros / total, 2) if total else 0.0


def write_report(path, report):
    path.write_text(json.dumps(report, indent=4), encoding="utf-8")
    print(f"Saved {path}")


def run_quantization(benchmark, test_loader, models_dir):
    baseline = benchmark.load_model(benchmark.checkpoint)
    quantized = quantize_classifier(baseline)
    loss, accuracy, _ = evaluate(quantized, test_loader)
    return {
        **benchmark.provenance,
        "model_name": f"Quantized Optimized {benchmark.name} CNN",
        "quantization_type": "PyTorch dynamic int8 quantization",
        "test_accuracy": round(accuracy, 2),
        "test_loss": round(loss, 4),
        "model_size_mb": save_checkpoint(quantized, models_dir / "quantized_model.pt"),
        "parameters": parameter_count(baseline),
    }


def run_pruning(benchmark, train_loader, test_loader, models_dir, results_dir):
    reports = []
    for kind in ("unstructured", "structured"):
        for amount in (0.3, 0.6):
            model = benchmark.load_model(benchmark.checkpoint)
            original_parameters = parameter_count(model)
            widths = None
            if kind == "structured":
                model, widths = benchmark.prune_channels(model, amount)
            else:
                prune_unstructured(model, amount)
            _, initial_accuracy, _ = evaluate(model, test_loader)
            fine_tune(model, train_loader)
            remove_masks(model)
            loss, accuracy, _ = evaluate(model, test_loader)
            tag = f"{kind}_p{int(amount * 100)}"
            report = {
                **benchmark.provenance,
                "model_name": f"Pruned CNN ({kind}, {int(amount * 100)}%)",
                "pruning_type": kind,
                "pruning_amount": amount,
                "sparsity_percent": sparsity_percent(model),
                "test_accuracy_before_finetune": round(initial_accuracy, 2),
                "test_accuracy_after_finetune": round(accuracy, 2),
                "test_loss": round(loss, 4),
                "model_size_mb": save_checkpoint(model, models_dir / f"pruned_{tag}.pt", widths),
                "parameters": parameter_count(model),
                "fine_tune_epochs": FINE_TUNE_EPOCHS,
            }
            if benchmark.full_widths:
                report.update(original_parameters=original_parameters, widths=list(widths or benchmark.full_widths))
            write_report(results_dir / f"pruning_{tag}_metrics.json", report)
            reports.append(report)
    return reports


def timed_metrics(model, test_loader):
    loss, accuracy, latency = evaluate(model, test_loader)
    return {"test_accuracy": round(accuracy, 2), "test_loss": round(loss, 4), "ms_per_sample": round(latency, 4)}


def run_combined(benchmark, train_loader, test_loader, models_dir):
    baseline = benchmark.load_model(benchmark.checkpoint)
    baseline_metrics = timed_metrics(baseline, test_loader)
    model = benchmark.load_model(benchmark.checkpoint)
    prune_unstructured(model, 0.3)
    _, initial_accuracy, _ = evaluate(model, test_loader)
    fine_tune(model, train_loader)
    remove_masks(model)
    pruned = {
        **timed_metrics(model, test_loader),
        "test_accuracy_before_ft": round(initial_accuracy, 2),
        "model_size_mb": save_checkpoint(model, models_dir / "combined_pruned_only.pt"),
    }
    combined = quantize_classifier(model)
    return {
        **benchmark.provenance,
        "model_name": "Combined Pruned + Quantized CNN",
        "pruning_type": "unstructured",
        "pruning_amount": 0.3,
        "sparsity_percent": sparsity_percent(model),
        "quantization_type": "PyTorch dynamic int8 (Linear layers)",
        "parameters": parameter_count(baseline),
        "fine_tune_epochs": FINE_TUNE_EPOCHS,
        "baseline": baseline_metrics,
        "pruned_only": pruned,
        "combined": {
            **timed_metrics(combined, test_loader),
            "model_size_mb": save_checkpoint(combined, models_dir / "combined_model.pt"),
        },
    }


def run_seed_trial(benchmark, seed, checkpoint, accuracy):
    torch.manual_seed(seed)
    train_loader, test_loader = make_loaders(benchmark, train=True, seed=seed)
    model = benchmark.load_model(checkpoint)
    compact, widths = benchmark.prune_channels(deepcopy(model), 0.30)
    quantized = quantize_classifier(model)
    fine_tune(compact, train_loader)
    remove_masks(compact)
    save_checkpoint(quantized, checkpoint.with_name("quantized_model.pt"))
    save_checkpoint(compact, checkpoint.with_name("pruned_structured_p30.pt"), widths)
    return {
        "seed": seed,
        "baseline": accuracy,
        "dynamic_int8": evaluate(quantized, test_loader)[1],
        "structured_pruning_30pct": evaluate(compact, test_loader)[1],
    }


def run_cli(benchmark, argv=None):
    parser = argparse.ArgumentParser(description=f"Run {benchmark.name} compression benchmarks.")
    parser.add_argument("mode", choices=("quantize", "prune", "prune_int8"))
    args = parser.parse_args(argv)
    if not benchmark.checkpoint.is_file():
        parser.error(f"Missing baseline checkpoint: {benchmark.checkpoint}")
    models_dir = benchmark.checkpoint.parent
    results_dir = models_dir.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    train_loader, test_loader = make_loaders(benchmark, train=args.mode != "quantize")
    if args.mode == "quantize":
        filename = "quantization_metrics.json"
        report = run_quantization(benchmark, test_loader, models_dir)
    elif args.mode == "prune":
        filename = "pruning_summary.json"
        report = run_pruning(benchmark, train_loader, test_loader, models_dir, results_dir)
    else:
        filename = "pruning_int8_metrics.json"
        report = run_combined(benchmark, train_loader, test_loader, models_dir)
    write_report(results_dir / filename, report)
