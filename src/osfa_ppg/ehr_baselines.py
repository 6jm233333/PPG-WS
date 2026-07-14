from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


@dataclass(frozen=True)
class EHRBaselineSpec:
    key: str
    display_name: str
    aliases: tuple[str, ...]
    reference_name: str
    citation_keys: tuple[str, ...]
    dois: tuple[str, ...]
    source_model_families: tuple[str, ...]
    reference_endpoint: str
    implementation_scope: str
    candidate_models: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]


def load_ehr_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_baseline_specs(path: str | Path) -> tuple[dict[str, Any], dict[str, EHRBaselineSpec]]:
    config = load_ehr_config(path)
    shared = config["shared"]
    specs: dict[str, EHRBaselineSpec] = {}
    for key, raw in config["families"].items():
        specs[key] = EHRBaselineSpec(
            key=key,
            display_name=raw["display_name"],
            aliases=tuple(raw["aliases"]),
            reference_name=raw["reference_name"],
            citation_keys=tuple(raw["citation_keys"]),
            dois=tuple(str(value) for value in raw["dois"]),
            source_model_families=tuple(raw["source_model_families"]),
            reference_endpoint=raw["reference_endpoint"],
            implementation_scope=config["implementation_scope"],
            candidate_models=tuple(raw["candidate_models"]),
            numeric_features=tuple(shared["common_numeric"] + raw["additional_numeric"]),
            categorical_features=tuple(shared["common_categorical"] + raw["additional_categorical"]),
        )
    for spec in specs.values():
        if len(spec.citation_keys) != len(spec.dois):
            raise ValueError(f"Citation-key/DOI mismatch for {spec.display_name}")
    citation_count = sum(len(spec.citation_keys) for spec in specs.values())
    if citation_count != int(config["cited_reference_count"]):
        raise ValueError(f"Expected {config['cited_reference_count']} cited references; got {citation_count}")
    reporting_taxonomy = config.get("reporting_taxonomy", {})
    expected_spaces = {"acute", "chronic_status"}
    if set(reporting_taxonomy) != expected_spaces:
        raise ValueError("Reporting taxonomy must define acute and chronic_status")
    known_aliases = {
        alias.casefold()
        for spec in specs.values()
        for alias in (spec.key, spec.display_name, *spec.aliases)
    }
    for label_space, definition in reporting_taxonomy.items():
        families = [str(value) for value in definition.get("families", [])]
        if len(families) != 8 or len({value.casefold() for value in families}) != 8:
            raise ValueError(f"{label_space} must define exactly eight unique reporting families")
        unknown = sorted(value for value in families if value.casefold() not in known_aliases)
        if unknown:
            raise ValueError(f"Unknown reporting families for {label_space}: {unknown}")
    return config, specs


def resolve_family(value: str, specs: dict[str, EHRBaselineSpec]) -> EHRBaselineSpec:
    normalized = value.strip().casefold()
    for spec in specs.values():
        candidates = {spec.key.casefold(), spec.display_name.casefold(), *(x.casefold() for x in spec.aliases)}
        if normalized in candidates:
            return spec
    raise KeyError(f"Unknown disease family: {value!r}")


def canonicalize_columns(frame: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    rename: dict[str, str] = {}
    for source, target in aliases.items():
        if source in frame.columns and target not in frame.columns:
            rename[source] = target
    return frame.rename(columns=rename).copy()


def validate_development_frame(frame: pd.DataFrame, required_columns: list[str]) -> None:
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Development CSV is missing required columns: {missing}")
    if set(frame["split"].astype(str)) != {"train", "val", "test"}:
        raise ValueError("Development split must contain exactly train, val, and test")
    if frame["y"].isna().any() or not set(frame["y"].astype(int).unique()).issubset({0, 1}):
        raise ValueError("Target y must be binary")
    if frame["sample_id"].astype(str).duplicated().any():
        raise ValueError("sample_id must be unique")
    subject_splits = frame.assign(subject_id=frame["subject_id"].astype(str)).groupby("subject_id")["split"].nunique()
    if (subject_splits > 1).any():
        raise ValueError("Subject leakage detected across train/val/test")
    assert_temporal_order(frame)


def assert_temporal_order(frame: pd.DataFrame) -> None:
    window_end = pd.to_datetime(frame["feature_window_end"], errors="coerce", utc=True)
    index_time = pd.to_datetime(frame["index_time"], errors="coerce", utc=True)
    evidence_cutoff = pd.to_datetime(frame["evidence_cutoff"], errors="coerce", utc=True)
    if window_end.isna().any() or index_time.isna().any() or evidence_cutoff.isna().any():
        raise ValueError(
            "feature_window_end, index_time, and evidence_cutoff must be valid timestamps"
        )
    if (window_end > index_time).any() or (window_end > evidence_cutoff).any():
        raise ValueError("Post-cutoff EHR information detected")


def assert_same_rows(frame: pd.DataFrame, row_manifest: pd.DataFrame, split_required: bool = True) -> None:
    left_source = frame.copy()
    right_source = row_manifest.copy()
    for data in (left_source, right_source):
        if "condition" not in data and "label" in data:
            data["condition"] = data["label"]
    columns = ["sample_id", "y", "condition", "regime", "family", "evidence_cutoff"]
    if split_required:
        columns.append("split")
    for name, data in (("EHR frame", left_source), ("matched-row manifest", right_source)):
        missing = sorted(set(columns) - set(data.columns))
        if missing:
            raise ValueError(f"{name} is missing exact-match columns: {missing}")
    left = left_source[columns].copy()
    right = right_source[columns].copy()
    for data in (left, right):
        data["sample_id"] = data["sample_id"].astype(str)
        data["y"] = data["y"].astype(int)
        for column in set(columns) - {"sample_id", "y"}:
            data[column] = data[column].astype(str)
    left = left.sort_values("sample_id").reset_index(drop=True)
    right = right.sort_values("sample_id").reset_index(drop=True)
    if not left.equals(right):
        raise ValueError(
            "EHR and PPG sample_id, target, condition, regime, family, "
            "evidence-cutoff, or split values are not identical"
        )


def select_available_features(
    frame: pd.DataFrame,
    spec: EHRBaselineSpec,
    forbidden: list[str],
) -> tuple[list[str], list[str]]:
    forbidden_set = set(forbidden)
    numeric = [name for name in spec.numeric_features if name in frame and frame[name].notna().any()]
    categorical = [name for name in spec.categorical_features if name in frame and frame[name].notna().any()]
    selected = set(numeric + categorical)
    leaked = sorted(selected & forbidden_set)
    if leaked:
        raise ValueError(f"Forbidden predictors selected: {leaked}")
    if not selected:
        raise ValueError(f"No configured predictors are available for {spec.display_name}")
    return numeric, categorical


def build_model_pipeline(
    model_name: str,
    numeric: list[str],
    categorical: list[str],
    seed: int,
) -> Pipeline:
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    preprocessor = ColumnTransformer(transformers, remainder="drop")

    if model_name == "lr_c0.1":
        model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, solver="liblinear", random_state=seed)
    elif model_name == "lr_c1":
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="liblinear", random_state=seed)
    elif model_name == "rf_300":
        model = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "hgb_200":
        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=15,
            class_weight="balanced",
            random_state=seed,
        )
    elif model_name == "mlp_1x64":
        model = MLPClassifier(
            hidden_layer_sizes=(64,),
            early_stopping=True,
            max_iter=500,
            random_state=seed,
        )
    elif model_name == "svm_rbf":
        model = SVC(
            C=1.0,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=seed,
        )
    else:
        raise KeyError(f"Unknown EHR model recipe: {model_name}")
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def predict_probability(model: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    probability = model.predict_proba(frame)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(frame), dtype=float)
    return np.asarray(probability[:, classes.index(1)], dtype=float)
