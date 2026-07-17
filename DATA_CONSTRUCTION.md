# Data construction protocol

This document defines the executable boundary between authorized clinical data
preparation and the released modeling code. Raw clinical records and waveforms
remain inside the institution-approved environment. The public builder consumes
only a frozen task manifest and temporally ordered beat-fiducial measurements.

## Prediction unit and time index

An acute sample is keyed by dataset, disease label, encounter, and regime.
Time zero is hospital admission in MIMIC-III and emergency-department arrival
in MC-MED. The primary acute evidence interval is:

~~~text
evidence_cutoff = t0 + 3 hours
evidence interval = [t0, evidence_cutoff]
~~~

Within each dataset, PPG and EHR use the same sample row, target, and cutoff.
PPG is fitted and selected only in MIMIC-III and applied unchanged to MC-MED;
the EHR reference is estimated independently inside each dataset. There is no
additional blind zone. Variables after the cutoff may define the target but
cannot be predictors. The builder rejects a feature_window_end later than the
cutoff.

## Acute warning label

Warning is early-encounter deterioration risk within a disease-defined cohort,
not de novo disease detection. For adverse trajectories, the event time is the
earliest supported post-anchor onset or adverse-outcome timestamp. If only final
outcome timing is available, the documented encounter-end timestamp is retained
as a proxy.

~~~text
positive: adverse trajectory and event_time > evidence_cutoff
negative: favorable/no-event trajectory and censor_time > evidence_cutoff
exclude: missing anchor; non-binary or review-required outcome; event within
         the evidence interval; missing event time; or inadequate negative
         follow-up
~~~

The outcome interval extends from the evidence cutoff to the observed event or
encounter end and therefore has variable duration.

## Acute prognosis label

The positive class is an unfavorable encounter trajectory: death, expired or
hospice/comfort-care status, transfer to higher or post-acute care, ICU or
inpatient escalation without a recovery discharge, or length of stay of at
least 14 days. The negative class is discharge home or with home-health
support. MC-MED additionally permits the frozen short-observation proxy:
ED disposition=Observation, final disposition=No house dispo, duration no more
than 8 hours, and no conflicting high-risk evidence.

Structured rules are applied first. Unresolved records may enter only when the
frozen text extraction assigns favorable or unfavorable status without a
manual-review flag. Intermediate, unavailable, and unresolved rows are
excluded. Outcome fields and outcome text are never model inputs.

## Chronic/status label

Chronic/status tasks are encounter-level disease-presence classifications over
39 one-vs-rest labels disjoint from the 24 acute labels. Diagnosis membership is
frozen before fitting, and the patient split remains fixed.

For MC-MED, each eligible encounter contributes one retained index label. The
encounter tensor is paired with all 39 targets: the retained index label is
coded positive, whereas the other 38 non-index labels are coded as benchmark
negatives. These non-index zeros indicate that the corresponding condition was
not the retained index annotation; they do not establish clinically adjudicated
absence of every possible comorbid condition.

## Manuscript disease-family axes

Acute warning, acute prognosis, and chronic/status classification use the
same canonical reporting order:

1. Cardiovascular
2. Respiratory
3. Infection/Sepsis
4. Renal
5. Metabolic/Electrolyte
6. Neurological
7. Gastrointestinal/Hepatobiliary
8. Hematologic

The acute and chronic/status label spaces remain disjoint. The chronic/status
brain-metastasis label is assigned to Neurological according to the affected
organ system; no separate Oncologic reporting family is retained.

## Inclusion and exclusion

Include a row only when all of the following hold:

1. the disease/regime label is in the frozen taxonomy;
2. the anchor, target, and evidence cutoff are available;
3. at least two valid PPG beats occur within the authorized feature window;
4. the row has a binary target and no unresolved review flag;
5. its subject-level split is valid; and
6. its feature window ends no later than the common PPG/EHR evidence cutoff.

Every candidate row remains in the local task manifest. Excluded rows use
eligible=N and a non-empty exclusion_reason; only eligible rows are passed to
the tensor builder.

## Split construction

MIMIC-III subjects are assigned once to train, val, or test. All encounters,
diseases, and regimes for a subject inherit that assignment from one global
authorized `subject_id,split` registry. Every MIMIC-III task manifest must agree
with that registry. Extra registry subjects are permitted, but the registry is
not copied into tensors, row manifests, or release artifacts and is not
redistributed. MC-MED PPG rows are always `external_test`; no MC-MED row
participates in PPG preprocessing, model selection, threshold selection, or
calibration, and score orientation remains fixed as the positive-class
probability.

MC-MED EHR development, when authorized, uses MC-MED-only partitions or
out-of-fold predictions and is reported only as a dataset-specific reference.

## Beat-fiducial input

The beat table contains:

~~~text
sample_id,beat_order,T_pi,T_sp,A_on,A_sp,A_off,T_u,T_v,T_a,T_b,T_c
~~~

Times are seconds from pulse onset and amplitudes use the preprocessed PPG
channel's native units. beat_order must preserve acquisition order. Raw
waveform decoding and fiducial detection are acquisition-system adapters and
must be validated within each authorized environment; substituting a generic
peak detector would not reproduce the frozen representation.

## Executable build

~~~bash
python scripts/build_full17_tensors.py \
  --beats /authorized/path/beat_fiducials.csv \
  --manifest /authorized/path/task_manifest.csv \
  --subject-split-registry /authorized/path/mimic_subject_splits.csv \
  --output data/one_task
~~~

For MIMIC-III, the command writes x_train/y_train, x_val/y_val, and
x_test/y_test to tensor.npz. For MC-MED it writes test arrays only. The
companion row_manifest.csv is ordered exactly like the arrays and is required
by PPG training and frozen PPG evaluation commands.
