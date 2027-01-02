import { ArrowLeft, BarChart3, CheckCircle2, CircleAlert, Clock3, RotateCcw } from "lucide-react";
import Plot from "react-plotly.js";
import { Link, useParams } from "react-router-dom";
import { ApiError } from "../api/client";
import { useAuth } from "../auth/authContext";
import Button from "../components/ui/Button";
import Panel from "../components/ui/Panel";
import StatusIndicator from "../components/ui/StatusIndicator";
import { useDataset, useDatasetAnalysis, useResumeDatasetAnalysis } from "../hooks/useDatasets";
import type { DatasetAnalysisKpi } from "../types/dataset";
import "./dataset-analysis.css";

function errorText(error: Error | null) {
  return error instanceof ApiError ? error.message : error?.message ?? "The request could not be completed.";
}

function display(value: unknown): string {
  if (typeof value === "number") return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  if (value === null || value === undefined) return "Not available";
  if (Array.isArray(value)) return value.map(display).join(", ");
  if (typeof value === "object") return JSON.stringify(value) ?? String(value);
  return String(value);
}

function AnalysisProgress({ status }: { status: string }) {
  return (
    <div className="axis-analysis__progress" role="status" aria-live="polite">
      <span className="axis-analysis__spinner" aria-hidden="true" />
      <div>
        <strong>{status === "PENDING" ? "Analysis is queued" : "Analysis is running"}</strong>
        <span>Dataset profiling and deterministic analytics are being saved. You can leave this page and reopen the run later.</span>
      </div>
    </div>
  );
}

function KpiCard({ kpi }: { kpi: DatasetAnalysisKpi }) {
  return (
    <article className="axis-analysis__kpi">
      <span>{kpi.label}</span>
      <strong>{display(kpi.value)}</strong>
      <small>{kpi.unit} · {kpi.formula}</small>
      <small>Based on {kpi.source_columns.join(", ")}</small>
    </article>
  );
}

export default function DatasetAnalysisPage() {
  const { analysisId } = useParams<{ analysisId: string }>();
  const { csrfToken } = useAuth();
  const analysis = useDatasetAnalysis(analysisId);
  const run = analysis.data;
  const dataset = useDataset(run?.dataset_id);
  const resume = useResumeDatasetAnalysis();
  const result = run?.result;
  const active = run?.status === "PENDING" || run?.status === "RUNNING";

  if (analysis.isPending) {
    return <main className="axis-analysis"><div className="axis-analysis__state">Loading analysis run…</div></main>;
  }
  if (analysis.isError || !run) {
    return (
      <main className="axis-analysis">
        <Link className="axis-analysis__back" to="/data"><ArrowLeft size={15} /> Dataset Centre</Link>
        <div className="axis-analysis__state is-error" role="alert">{errorText(analysis.error)}</div>
      </main>
    );
  }

  return (
    <main className="axis-analysis">
      <Link className="axis-analysis__back" to="/data"><ArrowLeft size={15} /> Dataset Centre</Link>
      <header className="axis-analysis__heading">
        <div className="axis-analysis__heading-main">
          <span className="axis-analysis__icon"><BarChart3 size={20} /></span>
          <div>
            <span className="axis-analysis__eyebrow">DATA INTELLIGENCE / ANALYSIS RUN</span>
            <h1>{dataset.data?.name ?? "Dataset analysis"}</h1>
            <p>{run.execution_mode === "deterministic" ? "Deterministic analysis · no Gemini required" : "Deterministic analysis with optional AI interpretation"}</p>
          </div>
        </div>
        <StatusIndicator
          status={active ? "pending" : run.status === "COMPLETED" ? "success" : run.status === "INTERRUPTED" ? "warning" : "error"}
          label={run.status}
        />
      </header>

      {active && <AnalysisProgress status={run.status} />}
      {run.status === "FAILED" && (
        <div className="axis-analysis__failure" role="alert">
          <CircleAlert size={18} />
          <div><strong>Analysis did not complete</strong><span>{run.error_message ?? "The analysis could not be completed. Start a new run from Dataset Centre."}</span></div>
          <Link to="/data">Return to Dataset Centre</Link>
        </div>
      )}
      {run.status === "INTERRUPTED" && (
        <div className="axis-analysis__failure">
          <CircleAlert size={18} />
          <div><strong>Analysis was interrupted</strong><span>{run.error_message ?? "The run can be resumed from its saved workflow checkpoint."}</span></div>
          <Button
            disabled={!csrfToken || resume.isPending}
            icon={<RotateCcw size={14} />}
            onClick={() => csrfToken && resume.mutate({ analysisId: run.id, csrfToken })}
          >{resume.isPending ? "Resuming…" : "Resume analysis"}</Button>
        </div>
      )}
      {resume.isError && <p className="axis-analysis__error" role="alert">{errorText(resume.error)}</p>}

      {run.status === "COMPLETED" && result && (
        <>
          <section className="axis-analysis__overview" aria-label="Analysis overview">
            <article><span>Dataset type</span><strong>{result.dataset_type.replaceAll("_", " ")}</strong></article>
            <article><span>Source rows</span><strong>{result.profile.dataset_overview.row_count.toLocaleString()}</strong></article>
            <article><span>Columns</span><strong>{result.profile.dataset_overview.column_count}</strong></article>
            <article><span>Quality findings</span><strong>{result.data_quality.quality_issue_count}</strong></article>
          </section>

          <div className="axis-analysis__grid">
            <Panel title="Data quality" description="Measured missing values, duplicates, constants, and detected outliers">
              <div className="axis-analysis__quality-summary">
                <div><span>Missing cells</span><strong>{result.profile.dataset_overview.total_missing_values.toLocaleString()}</strong></div>
                <div><span>Non-finite values</span><strong>{result.profile.dataset_overview.non_finite_values.toLocaleString()}</strong></div>
                <div><span>Duplicate rows</span><strong>{result.profile.dataset_overview.duplicate_rows.toLocaleString()}</strong></div>
                <div><span>Quality checks</span><strong>{result.data_quality.quality_issue_count}</strong></div>
              </div>
              {result.data_quality.issues.length ? <ul className="axis-analysis__list">{result.data_quality.issues.map((item) => <li key={item}>{item}</li>)}</ul> : <p className="axis-analysis__quiet">No issues were found by the checks that ran.</p>}
              <div className="axis-analysis__column-profiles">
                {Object.entries(result.profile.column_profiles).map(([name, column]) => (
                  <article key={name}>
                    <strong>{name}</strong><span>{column.data_type} · {column.column_type}</span>
                    <small>{column.missing_values.toLocaleString()} missing ({column.missing_percentage}%) · {column.unique_values.toLocaleString()} unique</small>
                  </article>
                ))}
              </div>
            </Panel>

            <Panel title="KPI dashboard" description="Only measures supported by detected dataset columns">
              {result.kpis.length ? <div className="axis-analysis__kpis">{result.kpis.map((kpi) => <KpiCard key={kpi.key} kpi={kpi} />)}</div> : <p className="axis-analysis__quiet">No dataset-specific KPI could be calculated from the available columns.</p>}
              {result.unavailable_analyses.length > 0 && (
                <div className="axis-analysis__unavailable">
                  <h3>Not calculated</h3>
                  {result.unavailable_analyses.map((item) => <p key={item.analysis}><strong>{item.analysis}:</strong> {item.reason}</p>)}
                </div>
              )}
            </Panel>

            <Panel title="Statistical analytics" description="Descriptive summaries, distributions, and pairwise correlations">
              {Object.entries(result.analytics.descriptive_statistics.numeric_statistics).length > 0 && (
                <div className="axis-analysis__table-wrap">
                  <table><thead><tr><th>Numeric column</th><th>Count</th><th>Mean</th><th>Median</th><th>Std. dev.</th><th>Range</th></tr></thead>
                    <tbody>{Object.entries(result.analytics.descriptive_statistics.numeric_statistics).map(([name, stats]) => (
                      <tr key={name}><th>{name}</th><td>{display(stats.count)}</td><td>{display(stats.mean)}</td><td>{display(stats.median)}</td><td>{display(stats.standard_deviation)}</td><td>{display(stats.minimum)} – {display(stats.maximum)}</td></tr>
                    ))}</tbody>
                  </table>
                </div>
              )}
              {Object.keys(result.analytics.correlation_analysis.correlation_matrix).length ? (
                <div className="axis-analysis__table-wrap">
                  <table><thead><tr><th>{result.analytics.correlation_analysis.method} correlation</th>{Object.keys(result.analytics.correlation_analysis.correlation_matrix).map((name) => <th key={name}>{name}</th>)}</tr></thead>
                    <tbody>{Object.entries(result.analytics.correlation_analysis.correlation_matrix).map(([row, values]) => <tr key={row}><th>{row}</th>{Object.keys(result.analytics.correlation_analysis.correlation_matrix).map((column) => <td key={column}>{display(values[column])}</td>)}</tr>)}</tbody>
                  </table>
                </div>
              ) : <p className="axis-analysis__quiet">{result.analytics.correlation_analysis.message ?? "Correlation analysis is unavailable for the detected columns."}</p>}
              {Object.entries(result.analytics.descriptive_statistics.categorical_statistics).length > 0 && (
                <div className="axis-analysis__distributions">
                  <h3>Categorical distributions</h3>
                  {Object.entries(result.analytics.descriptive_statistics.categorical_statistics).map(([name, stats]) => (
                    <article key={name}>
                      <strong>{name}</strong>
                      <span>{stats.unique_values.toLocaleString()} unique · most frequent: {stats.most_frequent ?? "not available"}</span>
                      <p>{Object.entries(stats.frequency).map(([value, count]) => `${value}: ${count.toLocaleString()}`).join(" · ") || "No non-missing values"}</p>
                    </article>
                  ))}
                </div>
              )}
              {Object.entries(result.analytics.distribution_analysis.numeric_distributions).length > 0 && (
                <div className="axis-analysis__distributions">
                  <h3>Numeric distribution checks</h3>
                  {Object.entries(result.analytics.distribution_analysis.numeric_distributions).map(([name, distribution]) => (
                    <article key={name}><strong>{name}</strong><span>Skewness: {display(distribution.skewness)} · {display(distribution.unique_values)} unique values</span></article>
                  ))}
                </div>
              )}
            </Panel>

            <Panel title="Interactive visualisations" description="Charts generated from available columns">
              {result.charts.length ? <div className="axis-analysis__charts">{result.charts.map((chart, index) => (
                <article key={`${chart.chart_type}-${chart.title}-${index}`}>
                  <h3>{chart.title}</h3>
                  <Plot data={chart.figure.data} layout={{ ...chart.figure.layout, autosize: true, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: "#d8cec2" } }} useResizeHandler style={{ width: "100%", height: "340px" }} config={{ responsive: true, displaylogo: false }} />
                </article>
              ))}</div> : <p className="axis-analysis__quiet">No visualisation could be generated from the available columns.</p>}
              {result.chart_notes.map((note) => <p className="axis-analysis__quiet" key={note}>{note}</p>)}
            </Panel>

            <Panel title="Findings and recommendations" description="Evidence-based observations and data-quality follow-up">
              <div className="axis-analysis__findings">
                <section><h3>Findings</h3>{result.insights.length ? result.insights.map((item) => <article key={`${item.title}-${item.evidence}`}><strong>{item.title}</strong><p>{item.evidence}</p></article>) : <p className="axis-analysis__quiet">No findings were produced.</p>}</section>
                <section><h3>Recommendations</h3>{result.recommendations.length ? result.recommendations.map((item) => <article key={item.text}><p>{item.text}</p></article>) : <p className="axis-analysis__quiet">No recommendations are needed from the checks that ran.</p>}</section>
              </div>
            </Panel>

            <Panel title="Execution details" description="Persistent workflow and reproducibility information">
              <dl className="axis-analysis__execution">
                <div><dt>Run ID</dt><dd>{run.id}</dd></div>
                <div><dt>Workflow ID</dt><dd>{run.workflow_id ?? "Not assigned"}</dd></div>
                <div><dt>Execution mode</dt><dd>{run.execution_mode}</dd></div>
                <div><dt>Analysis engine</dt><dd>Deterministic AXIS analytics</dd></div>
                <div><dt>Created</dt><dd>{new Date(run.created_at).toLocaleString()}</dd></div>
                <div><dt>Started</dt><dd>{run.started_at ? new Date(run.started_at).toLocaleString() : "Not started"}</dd></div>
                <div><dt>Completed</dt><dd>{run.completed_at ? new Date(run.completed_at).toLocaleString() : "Not completed"}</dd></div>
                <div><dt>Rows after safe preprocessing</dt><dd>{result.processing.analysed_rows.toLocaleString()} ({result.processing.rows_removed.toLocaleString()} exact duplicates excluded)</dd></div>
              </dl>
              <p className="axis-analysis__processing"><CheckCircle2 size={14} /> {result.processing.method} Source data was not modified.</p>
            </Panel>
          </div>
        </>
      )}
      {run.status === "COMPLETED" && !result && <div className="axis-analysis__state is-error" role="alert">This completed run has no saved results.</div>}
      <footer className="axis-analysis__footer"><Clock3 size={14} /> Analysis history is stored with this owned dataset and can be reopened from Dataset Centre.</footer>
    </main>
  );
}
