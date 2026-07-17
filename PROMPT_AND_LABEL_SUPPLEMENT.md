# Prompt and label-construction supplement

This supplement records the task-level text-extraction instructions used during
authorized cohort construction. It is provided to make the boundary between
LLM-assisted extraction and deterministic label construction explicit. Raw
clinical text, row-level prompts, model responses, and access credentials are
not distributed.

## Scope and common safeguards

The released package begins after label construction. For the two LLM-assisted
steps, the frozen extractor was `DeepSeek-V3-250324` at temperature 0. Each
call returned strict JSON; records with missing, ambiguous, intermediate, or
manual-review-required outcomes were excluded from binary modeling. Target
construction text and fields were not model inputs. The row-specific context
and evidence span shown below were inserted from the authorized environment.

## Acute early warning: onset-time extraction

**Use.** This extraction supplies a disease-relevant onset timestamp to the
warning-label builder; it does not diagnose a condition. The builder forms the
3-hour target only after comparing the timestamp with the encounter anchor and
the common evidence cutoff.

**System instruction.**

> Clinical onset extractor. Return one JSON object only. Do not invent times.
> Use explicit symptom onset first; otherwise use the earliest defensible
> diagnostic, laboratory, imaging, physician, or treatment time. Arrival,
> roomed, or admission time may be a proxy only if the disease is already
> present. Any populated time must have minute-level precision; do not convert
> date-only evidence to midnight. Retain only short direct evidence.

**Row instruction.** The extractor receives the dataset, disease identifier and
names, encounter identifier, candidate time anchors, and a retrieved clinical
evidence span. It returns exactly: `onset_time`, `onset_time_type`,
`onset_basis`, `onset_evidence_text`, `onset_evidence_source`,
`onset_evidence_time`, `confidence`, `needs_manual_review`, and
`reason_if_unavailable`. Multi-chunk records are merged using the earliest
clinically supported timestamp; unsupported records return `unavailable`.

## Acute prognosis: encounter-outcome extraction

**Use.** Structured discharge and outcome rules are applied first. Text
extraction is used only according to the frozen calling scope for records that
require it, and hard structured unfavorable outcomes are not softened.

**System instruction.**

> Clinical deterioration-versus-recovery prognosis classifier. Return one JSON
> object only. Classify the encounter outcome as favorable, unfavorable,
> intermediate, or unavailable. Use structured disposition first, then
> discharge-summary or visit text. Treat death, hospice/comfort care, terminal
> disposition, post-acute placement, higher-care transfer, prolonged stay,
> persistent major deficit, or clear advanced-care need as unfavorable. Treat
> home or home-health discharge as favorable only when no conflicting
> deterioration signal exists. Keep evidence short and do not invent evidence.

**Row instruction.** The extractor receives encounter context, the structured
prelabel, and retrieved outcome text. It returns exactly: `prognosis_label`,
`prognosis_binary`, `prognosis_basis`, `prognosis_evidence_text`,
`prognosis_evidence_source`, `prognosis_evidence_time`, `confidence`,
`needs_manual_review`, and `reason_if_unavailable`. Only `favorable` (0) and
`unfavorable` (1) records without a review flag enter the binary task.

## Chronic/status classification: structured-label contract

No DeepSeek call, free-text extraction, or classification prompt was used for
this regime. Chronic/status labels are frozen one-vs-rest encounter-level
condition-membership labels derived in the authorized data environment before
model fitting. This is intentionally a deterministic label specification, not
an LLM prompt:

> For each prespecified chronic/status condition, assign 1 when the encounter
> belongs to that frozen condition cohort and 0 otherwise within that task's
> eligible comparison population. Do not infer membership from narrative text.
> Keep the condition, target, evidence cutoff, regime, and subject split fixed;
> exclude rows failing manifest eligibility. A patient has one global MIMIC-III
> split across all conditions and regimes.

The chronic/status label space contains 39 labels and is disjoint from the
24-label acute warning/prognosis space. The released tensor builder validates
the resulting manifest but does not recreate restricted cohort construction.

## Reproducibility boundary

The public implementation validates the frozen manifest, constructs Full17 PPG
tensors, fits PPG only in MIMIC-III, and evaluates it unchanged in MC-MED.
This supplement documents label provenance without releasing protected clinical
text or representing the two extraction templates as model inputs.
