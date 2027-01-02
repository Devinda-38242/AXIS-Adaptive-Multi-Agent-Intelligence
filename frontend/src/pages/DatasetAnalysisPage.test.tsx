import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { DatasetAnalysisResponse } from "../types/dataset";

const datasetHooks = vi.hoisted(() => ({
  useDataset: vi.fn(),
  useDatasetAnalysis: vi.fn(),
  useResumeDatasetAnalysis: vi.fn(),
}));

vi.mock("../hooks/useDatasets", () => datasetHooks);
vi.mock("../auth/authContext", () => ({ useAuth: () => ({ csrfToken: "test-csrf" }) }));
vi.mock("react-plotly.js", () => ({
  default: () => createElement("div", { "data-testid": "plotly-chart" }, "Rendered Plotly chart"),
}));

import DatasetAnalysisPage from "./DatasetAnalysisPage";

const result: NonNullable<DatasetAnalysisResponse["result"]> = {
  dataset_type: "inventory",
  execution_mode: "deterministic",
  profile: {
    dataset_overview: {
      row_count: 3,
      column_count: 2,
      duplicate_rows: 0,
      total_missing_values: 0,
      non_finite_values: 0,
      memory_usage_bytes: 128,
    },
    column_profiles: {
      stock: {
        data_type: "int64",
        column_type: "numerical",
        missing_values: 0,
        missing_percentage: 0,
        unique_values: 3,
        statistics: { mean: 4, median: 4, minimum: 1, maximum: 7 },
      },
    },
    data_quality: { issues: [], recommendations: [], quality_issue_count: 0 },
  },
  data_quality: { issues: [], recommendations: [], quality_issue_count: 0 },
  processing: {
    source_modified: false,
    source_rows: 3,
    analysed_rows: 3,
    rows_removed: 0,
    method: "Duplicates excluded; missing values retained.",
  },
  analytics: {
    descriptive_statistics: {
      numeric_statistics: {
        stock: { count: 3, mean: 4, median: 4, standard_deviation: 3, minimum: 1, maximum: 7 },
      },
      categorical_statistics: {},
    },
    correlation_analysis: { method: "pearson", correlation_matrix: {}, message: "At least two numerical columns are required." },
    distribution_analysis: { numeric_distributions: {}, categorical_distributions: {} },
  },
  kpis: [{
    key: "stock_units",
    label: "Total stock",
    value: 12,
    unit: "units",
    formula: "sum(stock)",
    source_columns: ["stock"],
    evidence_type: "calculated",
  }],
  charts: [{ chart_type: "histogram", title: "Stock distribution", figure: { data: [] } }],
  chart_notes: [],
  insights: [{ kind: "calculated", title: "Stock total", evidence: "Calculated from stock." }],
  recommendations: [{ kind: "recommendation", text: "Verify reorder thresholds." }],
  unavailable_analyses: [],
  ai_interpretation: null,
  ai_status: "not_requested",
};

const run: DatasetAnalysisResponse = {
  id: "analysis-1",
  dataset_id: "dataset-1",
  workflow_id: "workflow-1",
  status: "COMPLETED",
  execution_mode: "deterministic",
  result,
  error_message: null,
  created_at: "2026-01-01T00:00:00Z",
  started_at: "2026-01-01T00:00:01Z",
  completed_at: "2026-01-01T00:00:02Z",
};

function renderPage() {
  return renderToStaticMarkup(createElement(
    MemoryRouter,
    { initialEntries: ["/data/analyses/analysis-1"] },
    createElement(Routes, null, createElement(Route, { path: "/data/analyses/:analysisId", element: createElement(DatasetAnalysisPage) })),
  ));
}

describe("Dataset analysis workspace", () => {
  beforeEach(() => {
    datasetHooks.useDataset.mockReturnValue({ data: { name: "inventory.csv" } });
    datasetHooks.useDatasetAnalysis.mockReturnValue({ isPending: false, isError: false, data: run });
    datasetHooks.useResumeDatasetAnalysis.mockReturnValue({ isPending: false, isError: false, mutate: vi.fn() });
  });

  it("shows persisted progress states while a run is pending", () => {
    datasetHooks.useDatasetAnalysis.mockReturnValue({ isPending: false, isError: false, data: { ...run, status: "PENDING", result: null } });
    const markup = renderPage();
    expect(markup).toContain("Analysis is queued");
    expect(markup).toContain("leave this page and reopen the run later");
  });

  it("renders KPI, statistics, findings, execution details, and Plotly visualisations", () => {
    const markup = renderPage();
    expect(markup).toContain("Total stock");
    expect(markup).toContain("Statistical analytics");
    expect(markup).toContain("Stock distribution");
    expect(markup).toContain("Rendered Plotly chart");
    expect(markup).toContain("Findings and recommendations");
    expect(markup).toContain("Deterministic AXIS analytics");
  });

  it("shows failed analysis status and recovery guidance", () => {
    datasetHooks.useDatasetAnalysis.mockReturnValue({
      isPending: false,
      isError: false,
      data: { ...run, status: "FAILED", result: null, error_message: "The analysis did not complete." },
    });
    const markup = renderPage();
    expect(markup).toContain("Analysis did not complete");
    expect(markup).toContain("The analysis did not complete.");
    expect(markup).toContain("Return to Dataset Centre");
  });
});
