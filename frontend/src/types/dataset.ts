import type { Data, Layout } from "plotly.js";

export type DatasetFormat = "csv" | "xlsx";

export interface DatasetSummary {
  id: string;
  name: string;
  file_format: DatasetFormat;
  size_bytes: number;
  row_count: number;
  column_count: number;
  processing_status: string;
  created_at: string;
  latest_analysis_id: string | null;
  latest_analysis_status: DatasetAnalysisStatus | null;
}

export type DatasetAnalysisStatus = "PENDING" | "RUNNING" | "COMPLETED" | "FAILED" | "INTERRUPTED";

export interface DatasetAnalysisKpi {
  key: string;
  label: string;
  value: number;
  unit: string;
  formula: string;
  source_columns: string[];
  evidence_type: string;
}

export interface DatasetAnalysisChart {
  chart_type: string;
  title: string;
  figure: {
    data: Data[];
    layout?: Partial<Layout>;
  };
}

export interface DatasetIntelligenceResult {
  dataset_type: string;
  execution_mode: "deterministic" | "ai_enhanced";
  profile: DatasetProfile["profile"];
  data_quality: DatasetProfile["profile"]["data_quality"];
  processing: {
    source_modified: boolean;
    source_rows: number;
    analysed_rows: number;
    rows_removed: number;
    method: string;
  };
  analytics: {
    descriptive_statistics: {
      numeric_statistics: Record<string, Record<string, unknown>>;
      categorical_statistics: Record<string, {
        unique_values: number;
        most_frequent: string | null;
        frequency: Record<string, number>;
        missing_values: number;
      }>;
    };
    correlation_analysis: {
      method: string;
      correlation_matrix: Record<string, Record<string, number | null>>;
      message?: string;
    };
    distribution_analysis: {
      numeric_distributions: Record<string, Record<string, unknown>>;
      categorical_distributions: Record<string, Record<string, number>>;
    };
  };
  kpis: DatasetAnalysisKpi[];
  charts: DatasetAnalysisChart[];
  chart_notes: string[];
  insights: Array<{ kind: string; title: string; evidence: string }>;
  recommendations: Array<{ kind: string; text: string }>;
  unavailable_analyses: Array<{ analysis: string; reason: string }>;
  ai_interpretation: string | null;
  ai_status: string;
}

export interface DatasetAnalysisResponse {
  id: string;
  dataset_id: string;
  workflow_id: string | null;
  status: DatasetAnalysisStatus;
  execution_mode: "deterministic" | "ai_enhanced";
  result: DatasetIntelligenceResult | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface DatasetAnalysisListResponse {
  items: DatasetAnalysisResponse[];
  total: number;
  offset: number;
  limit: number;
}

export interface DatasetListResponse {
  items: DatasetSummary[];
  total: number;
  offset: number;
  limit: number;
}

export interface DatasetAnalysisSummaryResponse {
  completed_total: number;
}

export interface DatasetColumn {
  name: string;
  data_type: string;
}

export interface DatasetDetail extends DatasetSummary {
  columns: DatasetColumn[];
}

export interface DatasetPreview {
  dataset_id: string;
  columns: DatasetColumn[];
  rows: Array<Record<string, unknown>>;
  total_rows: number;
  offset: number;
  limit: number;
}

export interface DatasetColumnProfile {
  data_type: string;
  column_type: string;
  missing_values: number;
  non_finite_values?: number;
  missing_percentage: number;
  unique_values: number;
  statistics?: Record<string, number> | null;
  top_values?: Record<string, number>;
}

export interface DatasetProfile {
  dataset_id: string;
  profile: {
    dataset_overview: {
      row_count: number;
      column_count: number;
      duplicate_rows: number;
      total_missing_values: number;
      non_finite_values: number;
      memory_usage_bytes: number;
    };
    column_profiles: Record<string, DatasetColumnProfile>;
    data_quality: { issues: string[]; recommendations: string[]; quality_issue_count: number };
  };
}
