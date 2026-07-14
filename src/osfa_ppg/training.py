from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .metrics import select_chronic_threshold, select_f1_threshold
from .models import resnet1d18


def _loader(x: np.ndarray, y: np.ndarray, batch_size: int, balanced: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)))
    sampler = None
    if balanced:
        counts = np.bincount(y.astype(int), minlength=2)
        if counts.min() > 0:
            weights = np.where(y == 1, counts[0] / counts[1], 1.0).astype(np.float64)
            sampler = WeightedRandomSampler(torch.from_numpy(weights), len(weights), replacement=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=sampler is None and balanced, sampler=sampler)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size)
    output: list[np.ndarray] = []
    for (batch,) in loader:
        probability = torch.sigmoid(model(batch.to(device)).squeeze(1))
        output.append(probability.cpu().numpy())
    return np.concatenate(output)


def fit_label_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 200,
    patience: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    device: str = "auto",
) -> tuple[nn.Module, dict]:
    target = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device if device != "auto" else "cpu")
    model = resnet1d18(dropout=dropout).to(target)
    counts = np.bincount(y_train.astype(int), minlength=2)
    if counts.min() == 0:
        raise ValueError("Training split must contain both classes")
    positive_weight = float(counts[0] / counts[1])
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, dtype=torch.float32, device=target)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loader = _loader(x_train, y_train, batch_size, balanced=True)

    best_state = None
    best_auprc = -np.inf
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(target), yb.to(target)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb).squeeze(1), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_probability = predict(model, x_val, batch_size, target)
        val_auprc = float(average_precision_score(y_val, val_probability))
        threshold, threshold_metrics = select_f1_threshold(y_val, val_probability)
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "val_AUPRC": val_auprc,
                "val_F1": threshold_metrics["F1"],
                "threshold": threshold,
            }
        )
        if val_auprc > best_auprc:
            best_auprc = val_auprc
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    if best_state is None:
        raise RuntimeError("No checkpoint was selected")
    model.load_state_dict(best_state)
    val_probability = predict(model, x_val, batch_size, target)
    threshold, validation_metrics = select_f1_threshold(y_val, val_probability)
    selection = {
        "best_epoch": best_epoch,
        "checkpoint_metric": "validation_AUPRC",
        "operating_threshold": threshold,
        "threshold_source": "MIMIC_validation_max_F1",
        "score_orientation": "positive_class_probability",
        "validation_metrics": validation_metrics,
        "history": history,
    }
    return model.cpu(), selection


def fit_chronic_status_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seeds: tuple[int, ...] = (42, 2026),
    base_channels: tuple[int, ...] = (64,),
    learning_rates: tuple[float, ...] = (1e-3, 3e-4),
    dropouts: tuple[float, ...] = (0.1, 0.3),
    minimum_specificity: float = 0.2,
    epochs: int = 18,
    patience: int = 4,
    batch_size: int = 64,
    weight_decay: float = 1e-4,
    device: str = "auto",
) -> tuple[nn.Module, dict]:
    """Reproduce the validated chronic/status configuration-selection rule."""

    if set(base_channels) != {64}:
        raise ValueError("The submitted PPG-WS ResNet1D uses base_channels=64 for every task")

    target = torch.device(
        "cuda"
        if device == "auto" and torch.cuda.is_available()
        else device if device != "auto" else "cpu"
    )
    counts = np.bincount(y_train.astype(int), minlength=2)
    if counts.min() == 0:
        raise ValueError("Training split must contain both classes")
    positive_weight = float(counts[0] / counts[1])
    candidate_summaries: list[dict] = []
    best_overall = None

    for seed in seeds:
        for channels in base_channels:
            for learning_rate in learning_rates:
                for dropout in dropouts:
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    model = resnet1d18(base_channels=channels, dropout=dropout).to(target)
                    criterion = nn.BCEWithLogitsLoss(
                        pos_weight=torch.tensor(
                            positive_weight, dtype=torch.float32, device=target
                        )
                    )
                    optimizer = torch.optim.AdamW(
                        model.parameters(), lr=learning_rate, weight_decay=weight_decay
                    )
                    loader = _loader(x_train, y_train, batch_size, balanced=True)
                    best_trial = None
                    stale = patience
                    history: list[dict] = []

                    for epoch in range(1, epochs + 1):
                        model.train()
                        losses = []
                        for xb, yb in loader:
                            xb, yb = xb.to(target), yb.to(target)
                            optimizer.zero_grad(set_to_none=True)
                            loss = criterion(model(xb).squeeze(1), yb)
                            loss.backward()
                            optimizer.step()
                            losses.append(float(loss.detach().cpu()))

                        val_probability = predict(model, x_val, batch_size, target)
                        threshold, metrics = select_chronic_threshold(
                            y_val, val_probability, minimum_specificity
                        )
                        key = (
                            float(metrics["F1"]),
                            float(metrics["AUPRC"]),
                            float(metrics["Specificity"]),
                        )
                        row = {
                            "epoch": epoch,
                            "loss": float(np.mean(losses)),
                            "minimum_specificity": minimum_specificity,
                            "threshold": threshold,
                            "validation_metrics": metrics,
                        }
                        history.append(row)
                        epoch_best = (key, row)

                        if best_trial is None or epoch_best[0] > best_trial[0]:
                            best_trial = (
                                epoch_best[0],
                                deepcopy(model.state_dict()),
                                deepcopy(epoch_best[1]),
                            )
                            stale = patience
                        else:
                            stale -= 1
                        if stale <= 0:
                            break

                    trial_summary = {
                        "seed": seed,
                        "base_channels": channels,
                        "learning_rate": learning_rate,
                        "dropout": dropout,
                        "best_epoch": best_trial[2]["epoch"],
                        "selected_minimum_specificity": best_trial[2]["minimum_specificity"],
                        "operating_threshold": best_trial[2]["threshold"],
                        "validation_metrics": best_trial[2]["validation_metrics"],
                        "history": history,
                    }
                    candidate_summaries.append(trial_summary)
                    if best_overall is None or best_trial[0] > best_overall[0]:
                        best_overall = (
                            best_trial[0],
                            best_trial[1],
                            deepcopy(trial_summary),
                        )

    if best_overall is None:
        raise RuntimeError("No chronic/status configuration was selected")
    selected = best_overall[2]
    model = resnet1d18(
        base_channels=int(selected["base_channels"]),
        dropout=float(selected["dropout"]),
    )
    model.load_state_dict(best_overall[1])
    selection = {
        "selection_protocol": "chronic_status_validation_grid",
        "selection_order": ["validation_F1", "validation_AUPRC", "validation_Specificity"],
        "operating_threshold": selected["operating_threshold"],
        "threshold_source": "MIMIC_validation_minimum_specificity",
        "score_orientation": "positive_class_probability",
        "selected": selected,
        "candidates": candidate_summaries,
    }
    return model.cpu(), selection
