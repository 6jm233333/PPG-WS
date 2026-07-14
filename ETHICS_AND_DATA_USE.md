# Ethics and data use

This repository contains modeling and evaluation code only. It does not grant
access to clinical data and must not be used to redistribute waveforms,
protected health information, direct identifiers, linkage keys, checkpoints
trained on restricted data, or sample-level clinical predictions.

MIMIC-III use requires credentialed PhysioNet access, completion of the
applicable training, and acceptance of its data-use agreement. MC-MED access is
controlled by the originating institution and the applicable ethics and
data-use approvals. Users are responsible for confirming that their local use,
storage, linkage, export, and publication are permitted.

MC-MED is a read-only external test cohort in this protocol. It cannot be used
to fit preprocessing, select labels or features, choose checkpoints, orient
scores, select thresholds, recalibrate, or refit models. Released prediction
ledgers must be de-identified with the provided merger; sample_id is retained
only for authorized local row matching and is removed by default.

The software is for retrospective research and reproducibility assessment. It
is not a medical device and must not be used for clinical decisions without
prospective validation, local calibration, safety analysis, and institutional
oversight.
