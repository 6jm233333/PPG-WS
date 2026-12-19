# PPG-WS

**Zenodo archive (v2026.7.14):** [10.5281/zenodo.25421960](https://doi.org/10.5281/zenodo.25421960)

Modeling-stage reproducibility package for a fixed 17-channel
photoplethysmography morphology representation. The distributed workflow
starts from authorized task manifests and temporally ordered beat-fiducial
tables. The repository provides:

1. manifest-validated Full17 tensor construction from authorized beat data;
2. a shared ResNet1D architecture with separately trained condition-specific
   binary classifiers;
3. MIMIC-III-only PPG fitting, checkpoint selection, and threshold selection,
   with score orientation fixed as `positive_class_probability`;
4. unchanged application of the fitted PPG pipeline to MC-MED;
5. dataset-specific structured-EHR references developed and evaluated within
   MIMIC-III or MC-MED under identical targets, cutoffs, and evaluation rows;
6. de-identified paired-ledger merging, uncertainty analysis, and table verification.

## Protocol boundary

MIMIC-III is the only PPG development system, and MC-MED is its frozen external
PPG test system. The external PPG evaluator refuses training arrays and has no
option for fitting, feature selection, threshold search, changing the fixed
positive-class-probability orientation, calibration, or checkpoint selection.
Structured-EHR results have a different role: each is a task-matched reference
estimated within the dataset in which it
is evaluated. They are not evidence of EHR cross-system transfer. These
constraints are implemented in `src/osfa_ppg` and checked in CI. The import
package retains the historical `osfa_ppg` path for compatibility; the displayed
method and software name is PPG-WS.

The release excludes raw waveform decoding, fiducial detection, clinical
linkage and cohort extraction, raw clinical data, direct identifiers, linkage
keys, trained checkpoints, and sample-level clinical predictions. DATA_ACCESS.md
describes local input schemas, DATA_CONSTRUCTION.md documents the upstream
contract, and ETHICS_AND_DATA_USE.md states the release boundary.

## Layout

~~~text
configs/                  Frozen PPG and structured-EHR settings
scripts/                  Build, train, evaluate, merge, and rebuild commands
src/osfa_ppg/             Modeling, ledger, metric, and table utilities
tables/                   Frozen public summaries and label taxonomy
tests/                    Synthetic tests with no clinical data
metadata/                 Content fingerprint and archive instructions
~~~

## Installation

Standard virtual environment:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
~~~

Windows activation uses .venv\Scripts\activate. An environment.yml and a
Dockerfile are also provided. The container uses the CPU PyTorch wheel.

## Quick verification

~~~bash
python -m unittest discover -s tests -v
python scripts/audit_release.py
python scripts/rebuild_tables.py --reference-only
python scripts/synthetic_end_to_end.py --output /tmp/ppg-ws-e2e
~~~

The final command exercises paired MIMIC-III and MC-MED chains, including
dataset-specific provenance checks, exact row/target/cutoff matching, restricted
EHR-ledger import, removal of linkage keys, and table reconstruction.

## Build Full17 tensors

The released builder starts from a frozen task manifest and ordered
beat-fiducial measurements. It validates inclusion flags, the three-hour acute
cutoff, predictor timestamps, binary targets, external-test status, and
subject-level split isolation before producing model arrays.

For every MIMIC-III task, the builder also requires one authorized global
`subject_id,split` registry. The same registry fixes each patient's partition
across all conditions, encounters, and regimes; it is a local linkage input and
is never copied into model outputs or the release.

Stored tensors use the time-major layout `[N, 500, 17]`. ResNet1D transposes
each batch internally to the channel-first layout `[N, 17, 500]` immediately
before the one-dimensional convolutional stem.

For each of the seven relative channels, `z_ref` is the median of the first 10
admissible beats in the same recording and the released implementation uses
`(z - z_ref) / (abs(z_ref) + 1e-12)`, matching the manuscript specification.

~~~bash
python scripts/build_full17_tensors.py \
  --beats /authorized/path/beat_fiducials.csv \
  --manifest /authorized/path/task_manifest.csv \
  --subject-split-registry /authorized/path/mimic_subject_splits.csv \
  --output data/one_task
~~~

See DATA_CONSTRUCTION.md for the warning, prognosis, chronic/status,
inclusion/exclusion, and split definitions. See PROMPT_AND_LABEL_SUPPLEMENT.md
for the concise extraction-prompt and structured-label provenance record.

## Train and frozen-evaluate PPG

Fit one label using MIMIC-III development tensors:

~~~bash
python scripts/train_mimic.py \
  --data data/mimic_task/tensor.npz \
  --row-manifest data/mimic_task/row_manifest.csv \
  --label acute_kidney_injury \
  --family Renal \
  --regime warning \
  --output artifacts/ppg/acute_kidney_injury
~~~

For chronic/status labels, the command uses the submitted eight-configuration
grid (two seeds, fixed `base_channels=64`, two learning rates, and two dropout values).
Each validation threshold must satisfy the single prespecified minimum
specificity of 0.20; configuration, epoch, and threshold selection are
ordered by validation F1, AUPRC, and specificity. Acute tasks retain their
separate validation-AUPRC checkpoint and validation-F1 threshold protocol.

Apply the fitted artifacts unchanged to matched MC-MED rows:

~~~bash
python scripts/evaluate_mcmed_frozen.py \
  --data data/mcmed_task/tensor.npz \
  --row-manifest data/mcmed_task/row_manifest.csv \
  --artifacts artifacts/ppg/acute_kidney_injury \
  --output predictions/ppg/acute_kidney_injury.csv
~~~

The row manifest is mandatory because the model array alone cannot establish
which authorized samples and targets correspond to its rows.

## Dataset-specific structured-EHR references

The acute and chronic/status label spaces are disjoint. Each clinical regime
spans exactly eight disease families, using the main-manuscript reporting names
and order:

- acute warning/prognosis: Cardiovascular, Respiratory,
  Infection/inflammation, Renal, Metabolic/electrolyte, Neurological,
  Digestive/hepatobiliary, and Hematologic;
- chronic/status: Cardiovascular, Respiratory, Infection/inflammation, Renal,
  Metabolic/electrolyte, Oncologic, Digestive/hepatobiliary, and Hematologic.

Thus acute uses Neurological where chronic/status uses Oncologic. Family-macro
results are computed within each label space and the two memberships are never
pooled.

Ten cited source studies anchor the family-matched candidate model classes and
domain variables. Numeric and categorical preprocessing, model selection, and
threshold selection are performed within the reference dataset. MIMIC-III EHR
is developed and evaluated within MIMIC-III; MC-MED EHR is developed and
evaluated within MC-MED. No EHR model is transported between systems.

~~~bash
python scripts/train_ehr_mimic.py \
  --data /authorized/path/mimic_ehr_features.csv \
  --row-manifest data/mimic_task/row_manifest.csv \
  --family Renal \
  --label acute_kidney_injury \
  --regime warning \
  --output artifacts/ehr/acute_kidney_injury
~~~

Diagnosis identifiers, free text, outcome fields, and post-cutoff variables
cannot be predictors.

When the restricted MC-MED EHR training pipeline cannot be released, verified
prediction ledgers can be imported only with an origin manifest and the matched
PPG rows:

~~~bash
python scripts/import_ehr_reference.py \
  --ppg predictions/ppg/mcmed.csv \
  --ehr /authorized/path/mcmed_ehr_predictions.csv \
  --ppg-provenance predictions/ppg/mcmed.provenance.json \
  --ehr-provenance /authorized/path/mcmed_ehr.provenance.json \
  --output predictions/ehr/mcmed_verified.csv
~~~

## Merge paired predictions and rebuild tables

For either dataset, merge matched PPG and dataset-specific EHR outputs into a
release ledger:

~~~bash
python scripts/merge_prediction_ledgers.py \
  --ppg predictions/ppg \
  --ehr predictions/ehr \
  --ppg-provenance predictions/ppg/provenance.json \
  --ehr-provenance predictions/ehr/provenance.json \
  --output predictions/deidentified/ledger.csv
~~~

The merger requires one-to-one equality of `sample_id`, dataset, split,
condition, regime, family, evidence cutoff, and target. It also requires PPG
fit/selection provenance from MIMIC-III and EHR fit/selection/evaluation
provenance from the row dataset. It removes `sample_id` and never carries
`subject_id` into the release ledger.

Rebuild and verify the result tables:

~~~bash
python scripts/rebuild_tables.py \
  --predictions predictions/deidentified \
  --output reproduced_tables
~~~

The command writes:

- per_label_metrics.csv with F1, AUPRC, AUROC, Brier, ECE, sensitivity,
  specificity, paired 95% bootstrap intervals, paired permutation p-values,
  and a small-sample flag for both datasets;
- macro_summary.csv with unweighted label-macro means and sample SD;
- positive_count_sensitivity.csv for minimum positive counts 1, 5, 10, and 20;
- reference_comparison.txt with PASS or detailed mismatches against
  tables/core_task_summary.csv.

Reference mismatch causes a non-zero exit. Bootstrap and permutation replicate
counts, confidence level, seed, tolerance, and small-sample thresholds are CLI
options.

The checked-in MC-MED tables contain frozen external PPG estimates,
dataset-specific MC-MED EHR references, and `Delta = PPG - EHR`. The EHR
columns do not represent a MIMIC-to-MC-MED EHR transfer.

## Manuscript-to-repository map

| Repository artifact | Manuscript location | Reproducibility role |
| --- | --- | --- |
| `tables/cohort_summary.csv` | Study Design, Table `tab:cohort` | Cohort counts and demographics for each dataset-regime row |
| `tables/core_task_summary.csv` | Submitted PDF Table A1 | Paired MIMIC-III and MC-MED PPG/EHR summaries used by the reference-table audit |
| `tables/disease_taxonomy.csv` | Clinical Regimes and Label Spaces; per-label appendices | Frozen 24-label acute and 39-label disjoint chronic/status taxonomy |
| `PROMPT_AND_LABEL_SUPPLEMENT.md` | Target construction and reproducibility supplement | Concise DeepSeek extraction templates for acute labels and the non-LLM chronic/status label contract |
| `src/osfa_ppg/features.py` | PPG Morphology Representation, Table `tab:full17-dictionary` | Full17 channel order, feature construction, interpolation, and preprocessing |
| `src/osfa_ppg/models.py` | Prediction Model | ResNet1D architecture and internal `[N, 500, 17]` to `[N, 17, 500]` transpose |
| `scripts/train_mimic.py` | Prediction Model; Model Selection and Evaluation | Separately trains one condition-specific MIMIC-III PPG classifier and records its frozen artifacts |
| `scripts/evaluate_mcmed_frozen.py` | Model Selection and Evaluation; frozen MC-MED results | Applies a MIMIC-III-selected PPG classifier to MC-MED without fitting or selection |
| `scripts/rebuild_tables.py` | Reproducibility and Statistical Reporting | Reconstructs metrics and compares summaries with the checked-in reference table |
| `scripts/audit_release.py` | Representation and Reproducibility Details | Checks release structure, frozen-protocol metadata, taxonomy, tables, and manifest integrity |

## Released scope

The frozen tables contain six dataset-regime summaries, cohort counts, 24 acute
labels, 39 disjoint chronic/status labels, and 87 paired MC-MED per-label estimates.
Small-label point estimates should be interpreted together with the generated
uncertainty and positive-count sensitivity outputs.

## Release identity

The software and method name is PPG-WS. CITATION.cff contains project-level
contributor metadata, and metadata/release_manifest.json provides a content
tree fingerprint in `tree_sha256`. `source_revision` is included only when an
immutable revision is supplied explicitly to `build_release_manifest.py`.
No repository URL or DOI is claimed until a real immutable
archive exists; the archiving steps are documented in metadata/ARCHIVING.md.
