# Data access and local schemas

No clinical data are distributed with this repository.

This is a modeling-stage package. Its first distributed inputs are authorized
task manifests and temporally ordered beat-fiducial tables. Raw waveform
decoding, fiducial detection, clinical linkage, and restricted cohort
extraction remain inside the institution-approved environment and are not
distributed.

## MIMIC-III

MIMIC-III and the matched waveform subset require credentialed PhysioNet access.
Users must complete the applicable training and data-use agreement and construct
the cohort under their own authorized environment.

Every MIMIC-III tensor build additionally requires one authorized local split
registry with exactly these fields:

```text
subject_id,split
```

`subject_id` must be unique and `split` must be `train`, `val`, or `test`.
The same registry is reused across every condition, encounter, and clinical
regime. It may contain subjects outside a given task manifest. Because it is a
linkage artifact, it is not redistributed and is never copied into builder
outputs or release artifacts. MIMIC-III builder invocations must include
`--subject-split-registry /authorized/path/mimic_subject_splits.csv`; MC-MED
does not use this registry.

## MC-MED

MC-MED is not publicly redistributed. Access is governed by the originating
institution and the study's ethics and data-use approvals. It remains a
read-only external test cohort for the PPG pipeline. Dataset-specific EHR
references may be fitted and evaluated within MC-MED under the applicable
authorization; they are never used to fit, select, or threshold PPG, or to
change its fixed positive-class-probability orientation.

## Tensor input

Authorized users can construct these files from beat-fiducial CSVs with
scripts/build_full17_tensors.py. The clinical anchors, labels, inclusion
rules, and split rules are specified in DATA_CONSTRUCTION.md.

Training NPZ files contain:

```text
x_train: float32 [N_train, 500, 17]
y_train: int64   [N_train]
x_val:   float32 [N_val, 500, 17]
y_val:   int64   [N_val]
x_test:  float32 [N_test, 500, 17]
y_test:  int64   [N_test]
```

External NPZ files contain test arrays only:

```text
x_test: float32 [N_external, 500, 17]
y_test: int64   [N_external]
```

The external evaluator rejects NPZ files containing `x_train`, `y_train`,
`x_val`, or `y_val`.

All stored tensors use `[N, 500, 17]` (batch, time, channel). ResNet1D
transposes them internally to `[N, 17, 500]` (batch, channel, time) before the
one-dimensional convolutional stem.

## Dataset-specific structured-EHR input

Structured-EHR models are task-matched references developed independently
within MIMIC-III or MC-MED. The EHR training CSV is one condition and regime
per file. It contains:

```text
sample_id,subject_id,split,y,family,condition,regime,evidence_cutoff,
feature_window_end,index_time
```

followed by the available structured variables listed in
`configs/ehr_baselines.yaml`. Development splits and any cross-validation
partitions are defined only within that EHR dataset. `feature_window_end` must
not be later than `index_time` or `evidence_cutoff`. The paired workflow stops
unless sample ID, target, condition, regime, family, and evidence cutoff match
the PPG evaluation rows exactly.

PPG training and frozen external evaluation each require their authorized row
manifest. The manifest is kept locally because `sample_id` is a linkage key;
it is removed by `scripts/merge_prediction_ledgers.py` unless
`--keep-sample-id` is explicitly requested for an authorized audit.

The PPG task manifest must also carry the canonical `condition`, `family`, and
`evidence_cutoff` fields. For backward-compatible local inputs,
`scripts/build_full17_tensors.py` accepts `label` as an alias for `condition`
and writes the canonical field into its row manifest.

## De-identified prediction ledger

The paired PPG--EHR table utilities accept de-identified CSV files with:

```text
dataset,split,condition,regime,family,evidence_cutoff,y_true,
ppg_probability,ehr_probability,ppg_threshold,ehr_threshold,
ppg_fit_dataset,ppg_selection_dataset,ppg_evaluation_dataset,ppg_test_refit,
ehr_fit_dataset,ehr_selection_dataset,ehr_evaluation_dataset,ehr_reference_type
```

For every MC-MED row, the PPG provenance must show MIMIC-III fitting and
selection with unchanged MC-MED evaluation, while EHR provenance must show
MC-MED fitting, selection, and evaluation. MIMIC-III rows analogously require
MIMIC-III EHR provenance. EHR references are therefore within-dataset
comparisons, not cross-system EHR transfer.

If the restricted EHR training workflow cannot be released, an authorized
sample-level prediction CSV may be validated with
`scripts/import_ehr_reference.py`. Its JSON provenance must contain `modality`,
`fit_dataset`, `selection_dataset`, `evaluation_dataset`, and
`reference_type=dataset_specific`.

Create the ledger from matched model outputs:

~~~bash
python scripts/merge_prediction_ledgers.py \
  --ppg predictions/ppg \
  --ehr predictions/ehr \
  --ppg-provenance predictions/ppg/provenance.json \
  --ehr-provenance predictions/ehr/provenance.json \
  --output predictions/deidentified_ledger.csv
~~~
