import { ApiError, apiClient, requireObject } from "./client";
import type { DatasetAnalysisListResponse, DatasetAnalysisResponse, DatasetAnalysisStatus, DatasetAnalysisSummaryResponse, DatasetDetail, DatasetFormat, DatasetListResponse, DatasetPreview, DatasetProfile, DatasetSummary } from "../types/dataset";

const analysisStatuses: DatasetAnalysisStatus[] = ["PENDING", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED"];

function parseSummary(input: unknown): DatasetSummary {
  const value = requireObject(input, "dataset");
  if (typeof value.id !== "string" || typeof value.name !== "string" || (value.file_format !== "csv" && value.file_format !== "xlsx") || typeof value.size_bytes !== "number" || typeof value.row_count !== "number" || typeof value.column_count !== "number" || typeof value.processing_status !== "string" || typeof value.created_at !== "string" || !(value.latest_analysis_id === null || typeof value.latest_analysis_id === "string") || !(value.latest_analysis_status === null || analysisStatuses.includes(value.latest_analysis_status as DatasetAnalysisStatus))) {
    throw new ApiError("The AXIS API returned an incomplete dataset record.");
  }
  return value as unknown as DatasetSummary;
}

function parseAnalysis(input: unknown): DatasetAnalysisResponse {
  const value = requireObject(input, "dataset analysis");
  if (typeof value.id !== "string" || typeof value.dataset_id !== "string" || !(value.workflow_id === null || typeof value.workflow_id === "string") || !analysisStatuses.includes(value.status as DatasetAnalysisStatus) || (value.execution_mode !== "deterministic" && value.execution_mode !== "ai_enhanced") || !(value.result === null || (typeof value.result === "object" && value.result !== null)) || !(value.error_message === null || typeof value.error_message === "string") || typeof value.created_at !== "string" || !(value.started_at === null || typeof value.started_at === "string") || !(value.completed_at === null || typeof value.completed_at === "string")) {
    throw new ApiError("The AXIS API returned an incomplete dataset analysis.");
  }
  return value as unknown as DatasetAnalysisResponse;
}

export async function listDatasets(options: { offset?: number; limit?: number; search?: string; fileFormat?: DatasetFormat | ""; signal?: AbortSignal } = {}): Promise<DatasetListResponse> {
  const { data } = await apiClient.get<unknown>("/api/v1/datasets", {
    params: { offset: options.offset ?? 0, limit: options.limit ?? 20, search: options.search || undefined, file_format: options.fileFormat || undefined },
    signal: options.signal,
  });
  const value = requireObject(data, "dataset list");
  if (!Array.isArray(value.items) || typeof value.total !== "number" || typeof value.offset !== "number" || typeof value.limit !== "number") {
    throw new ApiError("The AXIS API returned an invalid dataset list.");
  }
  return { items: value.items.map(parseSummary), total: value.total, offset: value.offset, limit: value.limit };
}

export async function uploadDataset(file: File, csrfToken: string): Promise<DatasetSummary> {
  const body = new FormData();
  body.append("file", file);
  const { data } = await apiClient.post<unknown>("/api/v1/datasets", body, {
    headers: { "X-CSRF-Token": csrfToken, "Content-Type": "multipart/form-data" },
    timeout: 120_000,
  });
  return parseSummary(data);
}

export async function getDataset(datasetId: string, signal?: AbortSignal): Promise<DatasetDetail> {
  const { data } = await apiClient.get<unknown>(`/api/v1/datasets/${encodeURIComponent(datasetId)}`, { signal });
  const value = requireObject(data, "dataset details");
  const summary = parseSummary(value);
  if (!Array.isArray(value.columns)) throw new ApiError("The AXIS API returned invalid dataset columns.");
  return { ...summary, columns: value.columns.map((item) => {
    const column = requireObject(item, "dataset column");
    if (typeof column.name !== "string" || typeof column.data_type !== "string") throw new ApiError("The AXIS API returned an invalid dataset column.");
    return { name: column.name, data_type: column.data_type };
  }) };
}

export async function getDatasetPreview(datasetId: string, offset = 0, limit = 25, signal?: AbortSignal): Promise<DatasetPreview> {
  const { data } = await apiClient.get<unknown>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/preview`, { params: { offset, limit }, signal });
  const value = requireObject(data, "dataset preview");
  if (typeof value.dataset_id !== "string" || !Array.isArray(value.columns) || !Array.isArray(value.rows) || typeof value.total_rows !== "number" || typeof value.offset !== "number" || typeof value.limit !== "number") throw new ApiError("The AXIS API returned an invalid dataset preview.");
  return value as unknown as DatasetPreview;
}

export async function getDatasetProfile(datasetId: string, signal?: AbortSignal): Promise<DatasetProfile> {
  const { data } = await apiClient.get<unknown>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/profile`, { signal });
  const value = requireObject(data, "dataset profile");
  if (typeof value.dataset_id !== "string" || typeof value.profile !== "object" || value.profile === null) throw new ApiError("The AXIS API returned an invalid dataset profile.");
  return value as unknown as DatasetProfile;
}

export async function createDatasetAnalysis(datasetId: string, csrfToken: string): Promise<DatasetAnalysisResponse> {
  const { data } = await apiClient.post<unknown>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/analyses`, { execution_mode: "deterministic" }, {
    headers: { "X-CSRF-Token": csrfToken },
  });
  return parseAnalysis(data);
}

export async function getDatasetAnalyses(datasetId: string, options: { offset?: number; limit?: number; signal?: AbortSignal } = {}): Promise<DatasetAnalysisListResponse> {
  const { data } = await apiClient.get<unknown>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/analyses`, {
    params: { offset: options.offset ?? 0, limit: options.limit ?? 20 },
    signal: options.signal,
  });
  const value = requireObject(data, "dataset analysis list");
  if (!Array.isArray(value.items) || typeof value.total !== "number" || typeof value.offset !== "number" || typeof value.limit !== "number") {
    throw new ApiError("The AXIS API returned an invalid dataset analysis list.");
  }
  return { items: value.items.map(parseAnalysis), total: value.total, offset: value.offset, limit: value.limit };
}

export async function getDatasetAnalysis(analysisId: string, signal?: AbortSignal): Promise<DatasetAnalysisResponse> {
  const { data } = await apiClient.get<unknown>(`/api/v1/dataset-analyses/${encodeURIComponent(analysisId)}`, { signal });
  return parseAnalysis(data);
}

export async function getDatasetAnalysisSummary(signal?: AbortSignal): Promise<DatasetAnalysisSummaryResponse> {
  const { data } = await apiClient.get<unknown>("/api/v1/dataset-analyses/summary", { signal });
  const value = requireObject(data, "dataset analysis summary");
  if (typeof value.completed_total !== "number" || value.completed_total < 0) {
    throw new ApiError("The AXIS API returned an invalid dataset analysis summary.");
  }
  return { completed_total: value.completed_total };
}

export async function resumeDatasetAnalysis(analysisId: string, csrfToken: string): Promise<DatasetAnalysisResponse> {
  const { data } = await apiClient.post<unknown>(`/api/v1/dataset-analyses/${encodeURIComponent(analysisId)}/resume`, undefined, {
    headers: { "X-CSRF-Token": csrfToken },
    timeout: 120_000,
  });
  return parseAnalysis(data);
}

export async function deleteDataset(datasetId: string, csrfToken: string): Promise<void> {
  await apiClient.delete(`/api/v1/datasets/${encodeURIComponent(datasetId)}`, { headers: { "X-CSRF-Token": csrfToken } });
}
