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
}

export interface DatasetListResponse {
  items: DatasetSummary[];
  total: number;
  offset: number;
  limit: number;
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
      memory_usage_bytes: number;
    };
    column_profiles: Record<string, DatasetColumnProfile>;
    data_quality: { issues: string[]; recommendations: string[]; quality_issue_count: number };
  };
}
