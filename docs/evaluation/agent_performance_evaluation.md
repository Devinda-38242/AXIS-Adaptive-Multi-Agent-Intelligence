# AXIS — Phase 05.1: Agent Performance Evaluation

This document describes the deterministic, Python-based agent evaluation framework implemented under `backend/app/evaluation/`.

## Architecture

The evaluation package is deliberately decoupled from the seven specialised agent implementations so agent execution logic remains untouched and evaluation requires zero LLM calls.

| Module | Responsibility |
| --- | --- |
| `backend/app/evaluation/models.py` | Pydantic models: `CheckCategory`, `CheckResult`, `AgentEvaluationResult`. |
| `backend/app/evaluation/helpers.py` | Shared numeric finiteness checks, section matching, and transparent score computation (`build_evaluation_result`). |
| `backend/app/evaluation/evaluators.py` | Dedicated evaluators for all seven specialised AXIS agents. |
| `backend/app/evaluation/runner.py` | `evaluate_agent_output()` and `evaluate_workflow_agents()` dispatchers with aggregate scoring. |
| `backend/app/evaluation/test_evaluation.py` | Deterministic pytest suite covering valid, partial, invalid, and edge-case outputs. |

## Scoring Methodology

Every check produces a `CheckResult` tagged with `CheckCategory`:
- `deterministic`: structural, schema, numerical, bounds, and cross-field consistency checks.
- `qualitative_text`: lightweight presence/coverage checks for required prose sections or disclosures.

Scores are computed transparently from actual checks with **no arbitrary weights or hardcoded values**:

```text
overall_score = round(passed_checks / total_checks, 4)   # 0.0 when total_checks == 0
```

`AgentEvaluationResult.details` also reports `deterministic_score` and `qualitative_score` separately so deterministic reliability is never masked by prose formatting.

## Evaluation Criteria by Agent

1. **Data Understanding (`evaluate_data_understanding`)**
   - Deterministic: non-empty string output, minimum completeness length.
   - Qualitative text: presence of all 6 required sections (Dataset Overview, Column Understanding, Data Types, Data Quality Observations, Analysis Opportunities, Recommendations).

2. **Data Processing (`evaluate_data_processing`)**
   - Deterministic: report dictionary availability, presence of `original_inspection` and `processed_inspection`, shape agreement with input/output DataFrames, row delta consistency with `duplicates_removed`, valid column counts, non-negative missing-value totals, verification that duplicates were removed.
   - Qualitative text: non-fallback explanation availability.

3. **Analytics (`evaluate_analytics`)**
   - Deterministic: `analysis_results` availability, presence of `dataset_overview`, `descriptive_statistics`, `correlation_analysis`, `distribution_analysis`, numerical finiteness (no `NaN`/`Infinity`), correlation bounds in `[-1.0, 1.0]`, optional `group_analysis` presence, `explanation_status` consistency.
   - Qualitative text: explanation availability.

4. **Prediction (`evaluate_prediction`)**
   - Deterministic: `prediction_results` availability, valid `task_type`, regression metrics (`mae`, `rmse`, `r2` finite; `rmse >= mae >= 0`), classification metrics (`accuracy`/`precision`/`recall`/`f1_score` in `[0, 1]`, square non-negative integer confusion matrix), non-empty predictions matching `actual_values` length, `explanation_status` consistency.
   - Qualitative text: explanation availability.

5. **Visualization (`evaluate_visualization`)**
   - Deterministic: `charts` list structure, `chart_count == len(charts)`, `chart_errors` list validity, optional `requested_count == len(charts) + len(chart_errors)`, valid Plotly figure structure (`data` non-empty with trace `type`, `layout` dict).
   - Qualitative text: explanation availability when charts exist.

6. **Research (`evaluate_research`)**
   - Deterministic: output dict validity, query presence, `source_count`/`document_source_count` consistency, academic source metadata completeness (title + provenance `doi`/`url`/`provider`), `synthesis_status` consistency with evidence availability and summary.
   - Qualitative text: research summary availability.

7. **Reporting (`evaluate_reporting`)**
   - Deterministic: `report_status` validity and consistency with report text, `missing_sections` list validity and agreement with `prepared_data`.
   - Qualitative text: Executive Summary presence, Limitations/Recommendations/Conclusion presence, disclosure of missing/unavailable sections when applicable.

## Mandatory vs. Conditional Checks

Checks fall into two execution patterns:
- **Mandatory checks**: Always run whenever an evaluator is invoked (e.g., `output_available`, `report_available`, `analysis_results_available`, `source_count_consistent`, `report_status_valid`). When the top-level output container is missing or invalid, evaluators return early with only the failed container check so downstream checks do not raise exceptions.
- **Conditional checks**: Executed only when the relevant context or optional data is present:
  - `original_shape_matches_input` (Data Processing): runs when `original_df` is supplied.
  - `duplicates_removed_verified` (Data Processing): runs when `duplicates_removed > 0` and processed duplicate count is reported.
  - `group_analysis_present` (Analytics): runs when `expect_group_analysis=True`.
  - `confusion_matrix_valid` (Prediction): runs for classification outputs containing `confusion_matrix`.
  - `predictions_match_actuals_length` (Prediction): runs when both `predictions` and `actual_values` are lists.
  - `requested_vs_generated_accounted` (Visualization): runs when `requested_count` is supplied.
  - `source_metadata_complete` (Research): runs when academic `sources` is non-empty.
  - `missing_sections_disclosed` (Reporting): runs when `missing_sections` is non-empty.

## Validation Behavior Refinements

- **Numeric validation (`is_finite_number`)**: Accepts finite Python `int`/`float` and NumPy `np.integer`/`np.floating` scalars while explicitly rejecting `bool`, `np.bool_`, complex numbers, `NaN`, and `Infinity`.
- **Correlation matrix validation**: Permits legitimate `None` values (e.g., undefined correlation for constant columns), but rejects strings, booleans, non-finite numbers, and values outside `[-1.0, 1.0]`.
- **Research metadata validation**: Rejects whitespace-only or non-string `title`, `doi`, `url`, and `provider` values; requires a non-empty `title` plus at least one non-empty provenance field (`doi`, `url`, or `provider`).
- **Bidirectional Reporting `missing_sections` consistency**: Checks both that unavailable `prepared_data` entries (`None`, empty dict `{}`, or blank string) appear in `missing_sections`, **and** that entries listed in `missing_sections` are actually unavailable in `prepared_data`. Supports `ReportingAgent` labels such as `"Data Processing (invalid output)"`.
- **Heading-aware section matching (`text_has_section`)**: By default (`heading_only=True`), matches only Markdown headings, numbered/bulleted headings, bold/colon-labeled lines, or short standalone heading lines to avoid false positives from keywords appearing in ordinary prose. Disclosure checks (such as `missing_sections_disclosed`) opt into body-text matching via `heading_only=False`.

## Limitations

- Automated checks validate structure, numerical sanity, consistency, and heading/section presence — they do **not** verify factual prose accuracy against external truth or evaluate writing quality semantically.
- Heading-aware matching significantly reduces prose false positives, but unconventional formatting without headings, colons, or numbering may still produce false negatives.
- No LLM-as-a-judge is used, by design, so scores remain reproducible and free of self-grading bias.
- Aggregate scores weight each executed check equally; conditional checks change `total_checks` depending on supplied options/data. Inspect `deterministic_score`, `qualitative_score`, and individual `CheckResult` entries when comparing runs.

## Running the Tests

From `backend/`:

```powershell
# Evaluation unit tests only
.venv\Scripts\python.exe -m pytest app/evaluation/test_evaluation.py -v

# Full application test suite
.venv\Scripts\python.exe -m pytest app -q
```
