import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { ArrowDown, ArrowUp, BarChart3, Database, FileSpreadsheet, FileText, HardDrive, Play, Search, Trash2, UploadCloud, X } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { ApiError } from "../api/client";
import Button from "../components/ui/Button";
import Panel from "../components/ui/Panel";
import StatusIndicator from "../components/ui/StatusIndicator";
import { useAuth } from "../auth/authContext";
import { useCreateDatasetAnalysis, useDataset, useDatasetAnalyses, useDatasetPreview, useDatasetProfile, useDatasets, useDeleteDataset, useUploadDataset } from "../hooks/useDatasets";
import type { DatasetFormat } from "../types/dataset";
import "./dataset-centre.css";
import "./dataset-centre-analysis.css";

const PAGE_SIZE = 20;

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(value: string) {
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
}

function errorText(error: Error | null) {
  return error instanceof ApiError ? error.message : error?.message ?? "The request could not be completed.";
}

export default function DatasetCentrePage() {
  const { csrfToken } = useAuth();
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const [search, setSearch] = useState("");
  const [fileFormat, setFileFormat] = useState<DatasetFormat | "">("");
  const [offset, setOffset] = useState(0);
  const [selectedId, setSelectedId] = useState<string>();
  const [previewOffset, setPreviewOffset] = useState(0);
  const [dragging, setDragging] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const datasets = useDatasets({ offset, search, fileFormat });
  const detail = useDataset(selectedId);
  const preview = useDatasetPreview(selectedId, previewOffset);
  const profile = useDatasetProfile(selectedId);
  const analyses = useDatasetAnalyses(selectedId);
  const upload = useUploadDataset();
  const remove = useDeleteDataset();
  const analyse = useCreateDatasetAnalysis();
  const items = datasets.data?.items ?? [];
  const selected = detail.data;
  const total = datasets.data?.total ?? 0;

  async function uploadFile(file?: File) {
    if (!file || !csrfToken) return;
    upload.reset();
    try {
      const created = await upload.mutateAsync({ file, csrfToken });
      setSelectedId(created.id);
      setPreviewOffset(0);
      setOffset(0);
    } catch {
      // The normalized mutation error is rendered in the upload panel.
    }
  }

  function onInputChange(event: ChangeEvent<HTMLInputElement>) {
    void uploadFile(event.target.files?.[0]);
    event.target.value = "";
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    void uploadFile(event.dataTransfer.files[0]);
  }

  async function deleteSelected() {
    if (!selectedId || !csrfToken) return;
    try {
      await remove.mutateAsync({ datasetId: selectedId, csrfToken });
      setSelectedId(undefined);
      setConfirmDelete(false);
    } catch {
      // The normalized mutation error remains visible in the detail panel.
    }
  }

  async function startAnalysis(datasetId: string) {
    if (!csrfToken) return;
    try {
      const run = await analyse.mutateAsync({ datasetId, csrfToken });
      navigate(`/data/analyses/${encodeURIComponent(run.id)}`);
    } catch {
      // The normalized mutation error is rendered beside the catalogue.
    }
  }

  function analysisStatus(status: string | null) {
    if (status === "COMPLETED") return { status: "success" as const, label: "Analysis complete" };
    if (status === "FAILED") return { status: "error" as const, label: "Analysis failed" };
    if (status === "INTERRUPTED") return { status: "warning" as const, label: "Analysis interrupted" };
    if (status === "RUNNING") return { status: "active" as const, label: "Analysis running" };
    if (status === "PENDING") return { status: "pending" as const, label: "Analysis queued" };
    return { status: "idle" as const, label: "Not analysed" };
  }

  return (
    <div className="axis-datasets">
      <header className="axis-datasets__heading">
        <div className="axis-datasets__identity">
          <span className="axis-datasets__mark"><Database size={20} /></span>
          <div><span className="axis-datasets__eyebrow">DATA INTELLIGENCE / MODULE 05</span><h1>Dataset Centre</h1><p>Manage your source files and inspect their data quality before analysis.</p></div>
        </div>
        <StatusIndicator status="online" label="Private to your account" />
      </header>

      <section className="axis-datasets__summary" aria-label="Dataset summary">
        <article><span>Datasets in catalogue</span><strong>{datasets.data?.total ?? "—"}</strong><small>Owned by your account</small></article>
        <article><span>CSV datasets</span><strong>{datasets.data?.items.filter((item) => item.file_format === "csv").length ?? "—"}</strong><small>Current page</small></article>
        <article><span>XLSX datasets</span><strong>{datasets.data?.items.filter((item) => item.file_format === "xlsx").length ?? "—"}</strong><small>Current page</small></article>
        <article><span>Upload limit</span><strong>25 MB</strong><small>CSV or XLSX files</small></article>
      </section>

      <div className="axis-datasets__main-grid">
        <div className="axis-datasets__left">
          <Panel id="upload" title="Add a dataset" description="Files are validated and stored privately under your account.">
            <div className={`axis-datasets__drop ${dragging ? "is-dragging" : ""} ${upload.isPending ? "is-uploading" : ""}`}
              onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)} onDrop={onDrop}>
              <input ref={inputRef} className="axis-datasets__file-input" type="file" accept=".csv,.xlsx,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" onChange={onInputChange} aria-label="Choose CSV or XLSX dataset" />
              <span className="axis-datasets__upload-icon"><UploadCloud size={22} /></span>
              <strong>{upload.isPending ? "Validating and processing file…" : "Drop a file to begin"}</strong>
              <p>CSV and Excel workbooks up to 25 MB</p>
              <Button variant="secondary" disabled={upload.isPending || !csrfToken} onClick={() => inputRef.current?.click()}>{upload.isPending ? "Uploading" : "Choose file"}</Button>
            </div>
            {upload.isSuccess && <p className="axis-datasets__notice is-success" role="status">Dataset “{upload.data.name}” was added to your catalogue.</p>}
            {upload.isError && <p className="axis-datasets__notice is-error" role="alert">{errorText(upload.error)}</p>}
            {!csrfToken && <p className="axis-datasets__hint">Secure session details are loading. Try again in a moment.</p>}
          </Panel>

          <Panel id="catalogue" title="Your catalogue" description={`${total} dataset${total === 1 ? "" : "s"} available to this account`} className="axis-datasets__catalogue">
            <div className="axis-datasets__filters">
              <label className="axis-datasets__search"><Search size={15} /><input value={search} onChange={(event) => { setSearch(event.target.value); setOffset(0); }} placeholder="Search datasets" aria-label="Search datasets" /></label>
              <select value={fileFormat} onChange={(event) => { setFileFormat(event.target.value as DatasetFormat | ""); setOffset(0); }} aria-label="Filter by file format"><option value="">All formats</option><option value="csv">CSV</option><option value="xlsx">XLSX</option></select>
            </div>
            {datasets.isPending ? <div className="axis-datasets__empty">Loading your datasets…</div> : datasets.isError ? <div className="axis-datasets__notice is-error" role="alert">{errorText(datasets.error)}</div> : items.length === 0 ? <div className="axis-datasets__empty"><Database size={22} /><strong>{search || fileFormat ? "No matching datasets" : "Your catalogue is empty"}</strong><span>Upload a CSV or XLSX file to begin exploring your data.</span></div> : (
              <div className="axis-datasets__list">
                {items.map((dataset) => {
                  const latestStatus = analysisStatus(dataset.latest_analysis_status);
                  return <div key={dataset.id} className={`axis-datasets__row ${dataset.id === selectedId ? "is-selected" : ""}`}>
                    <button type="button" className="axis-datasets__row-select" aria-label={`Inspect ${dataset.name}`} onClick={() => { setSelectedId(dataset.id); setPreviewOffset(0); setConfirmDelete(false); }}>
                      <span className="axis-datasets__file-icon">{dataset.file_format === "csv" ? <FileText size={17} /> : <FileSpreadsheet size={17} />}</span>
                      <span className="axis-datasets__row-main"><strong title={dataset.name}>{dataset.name}</strong><small>{formatBytes(dataset.size_bytes)} · {formatDate(dataset.created_at)}</small></span>
                    </button>
                    <span className="axis-datasets__row-shape">{dataset.row_count.toLocaleString()} × {dataset.column_count}</span>
                    <span className="axis-datasets__format">{dataset.file_format.toUpperCase()}</span>
                    <StatusIndicator status={dataset.processing_status === "ready" ? "online" : "pending"} label={dataset.processing_status} />
                    <div className="axis-datasets__row-analysis">
                      <StatusIndicator status={latestStatus.status} label={latestStatus.label} />
                      {dataset.latest_analysis_id && <Link className="axis-datasets__open-analysis" to={`/data/analyses/${encodeURIComponent(dataset.latest_analysis_id)}`} aria-label={`Open latest analysis for ${dataset.name}`}>Open latest</Link>}
                      <Button variant="secondary" icon={<Play size={12} />} disabled={!csrfToken || analyse.isPending} onClick={() => void startAnalysis(dataset.id)}>Analyse</Button>
                    </div>
                  </div>;
                })}
              </div>
            )}
            {analyse.isError && <p className="axis-datasets__notice is-error" role="alert">{errorText(analyse.error)}</p>}
            <footer className="axis-datasets__pagination"><span>{total ? `${offset + 1}–${Math.min(offset + PAGE_SIZE, total)} of ${total}` : "No records"}</span><div><Button variant="ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))} aria-label="Previous dataset page"><ArrowUp size={14} /></Button><Button variant="ghost" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)} aria-label="Next dataset page"><ArrowDown size={14} /></Button></div></footer>
          </Panel>
        </div>

        <div className="axis-datasets__right">
          {!selectedId ? <Panel title="Dataset inspection" description="Choose a catalogue item to see its preview and profile."><div className="axis-datasets__inspect-empty"><HardDrive size={23} /><strong>No dataset selected</strong><span>Dataset details and profiling results will appear here.</span></div></Panel> : detail.isPending ? <Panel title="Dataset inspection"><div className="axis-datasets__empty">Loading dataset details…</div></Panel> : detail.isError || !selected ? <Panel title="Dataset inspection"><p className="axis-datasets__notice is-error" role="alert">{errorText(detail.error)}</p></Panel> : <>
            <Panel title="Dataset details" description="File metadata and detected columns" action={<><Button variant="secondary" icon={<BarChart3 size={14} />} disabled={!csrfToken || analyse.isPending} onClick={() => void startAnalysis(selected.id)}>Analyse dataset</Button><Button variant="ghost" icon={<Trash2 size={14} />} onClick={() => { setConfirmDelete(true); remove.reset(); }}>Delete</Button></>}>
              <div className="axis-datasets__detail-head"><span className="axis-datasets__file-icon is-large">{selected.file_format === "csv" ? <FileText size={20} /> : <FileSpreadsheet size={20} />}</span><div><strong>{selected.name}</strong><small>{selected.file_format.toUpperCase()} · {formatBytes(selected.size_bytes)}</small></div><StatusIndicator status="online" label="Ready" /></div>
              <div className="axis-datasets__detail-stats"><div><span>Rows</span><strong>{selected.row_count.toLocaleString()}</strong></div><div><span>Columns</span><strong>{selected.column_count}</strong></div><div><span>Added</span><strong>{formatDate(selected.created_at)}</strong></div></div>
              {selected.columns.length > 0 && <div className="axis-datasets__columns"><h3>Detected columns</h3><div>{selected.columns.map((column) => <span key={column.name}><strong>{column.name}</strong><small>{column.data_type}</small></span>)}</div></div>}
              {confirmDelete && <div className="axis-datasets__confirm"><div><strong>Delete this dataset?</strong><span>The stored file and its catalogue record will be removed.</span></div><Button variant="ghost" icon={<X size={14} />} onClick={() => setConfirmDelete(false)}>Cancel</Button><Button disabled={remove.isPending} onClick={() => void deleteSelected()}>{remove.isPending ? "Deleting…" : "Confirm delete"}</Button></div>}
              {remove.isError && <p className="axis-datasets__notice is-error" role="alert">{errorText(remove.error)}</p>}
            </Panel>

            <Panel title="Previous analyses" description="Saved runs for this dataset">
              {analyses.isPending ? <div className="axis-datasets__empty">Loading analysis history…</div> : analyses.isError ? <p className="axis-datasets__notice is-error" role="alert">{errorText(analyses.error)}</p> : analyses.data?.items.length ? (
                <div className="axis-datasets__analysis-history">
                  {analyses.data.items.map((run) => {
                    const state = analysisStatus(run.status);
                    return <article key={run.id}>
                      <div><StatusIndicator status={state.status} label={state.label} /><small>{formatDate(run.created_at)}</small></div>
                      <Link to={`/data/analyses/${encodeURIComponent(run.id)}`}>Open results</Link>
                    </article>;
                  })}
                </div>
              ) : <div className="axis-datasets__empty">No analysis runs yet. Start an analysis to create the first result.</div>}
            </Panel>

            <Panel title="Data preview" description="A paginated sample from the stored dataset">
              {preview.isPending ? <div className="axis-datasets__empty">Loading preview…</div> : preview.isError ? <p className="axis-datasets__notice is-error" role="alert">{errorText(preview.error)}</p> : preview.data?.rows.length ? <>
                <div className="axis-datasets__table-wrap"><table><thead><tr>{preview.data.columns.map((column) => <th key={column.name}><span>{column.name}</span><small>{column.data_type}</small></th>)}</tr></thead><tbody>{preview.data.rows.map((row, index) => <tr key={`${preview.data?.offset}-${index}`}>{preview.data?.columns.map((column) => <td key={column.name}>{row[column.name] == null ? <span className="axis-datasets__null">null</span> : String(row[column.name])}</td>)}</tr>)}</tbody></table></div>
                <footer className="axis-datasets__pagination"><span>Rows {previewOffset + 1}–{Math.min(previewOffset + 25, preview.data.total_rows)} of {preview.data.total_rows.toLocaleString()}</span><div><Button variant="ghost" disabled={previewOffset === 0} onClick={() => setPreviewOffset(Math.max(0, previewOffset - 25))} aria-label="Previous preview rows"><ArrowUp size={14} /></Button><Button variant="ghost" disabled={previewOffset + 25 >= preview.data.total_rows} onClick={() => setPreviewOffset(previewOffset + 25)} aria-label="Next preview rows"><ArrowDown size={14} /></Button></div></footer>
              </> : <div className="axis-datasets__empty">No preview rows returned.</div>}
            </Panel>

            <Panel title="Data profile" description="Quality checks and descriptive statistics from the backend">
              {profile.isPending ? <div className="axis-datasets__empty">Profiling dataset…</div> : profile.isError ? <p className="axis-datasets__notice is-error" role="alert">{errorText(profile.error)}</p> : profile.data && <>
                <div className="axis-datasets__profile-summary"><div><span>Missing values</span><strong>{profile.data.profile.dataset_overview.total_missing_values.toLocaleString()}</strong></div><div><span>Duplicate rows</span><strong>{profile.data.profile.dataset_overview.duplicate_rows.toLocaleString()}</strong></div><div><span>Quality findings</span><strong>{profile.data.profile.data_quality.quality_issue_count}</strong></div></div>
                <div className="axis-datasets__profile-columns">{Object.entries(profile.data.profile.column_profiles).map(([name, column]) => <article key={name}><header><div><strong>{name}</strong><small>{column.data_type} · {column.column_type}</small></div><span>{column.missing_percentage}% missing</span></header><div className="axis-datasets__profile-facts"><span>{column.unique_values.toLocaleString()} unique</span>{column.statistics && <><span>Mean {column.statistics.mean.toLocaleString(undefined, { maximumFractionDigits: 3 })}</span><span>Median {column.statistics.median.toLocaleString(undefined, { maximumFractionDigits: 3 })}</span><span>Range {column.statistics.minimum.toLocaleString()}–{column.statistics.maximum.toLocaleString()}</span></>}</div></article>)}</div>
                {profile.data.profile.data_quality.issues.length > 0 && <div className="axis-datasets__quality"><h3>Quality findings</h3>{profile.data.profile.data_quality.issues.map((issue) => <p key={issue}>{issue}</p>)}</div>}
                {profile.data.profile.data_quality.recommendations.length > 0 && <div className="axis-datasets__quality"><h3>Profile recommendations</h3>{profile.data.profile.data_quality.recommendations.map((recommendation) => <p key={recommendation}>{recommendation}</p>)}</div>}
              </>}
            </Panel>
          </>}
        </div>
      </div>
    </div>
  );
}
