import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

const datasetHooks = vi.hoisted(() => ({
  useDatasets: vi.fn(),
  useDataset: vi.fn(),
  useDatasetPreview: vi.fn(),
  useDatasetProfile: vi.fn(),
  useDatasetAnalyses: vi.fn(),
  useUploadDataset: vi.fn(),
  useDeleteDataset: vi.fn(),
  useCreateDatasetAnalysis: vi.fn(),
}));

vi.mock("../hooks/useDatasets", () => datasetHooks);
vi.mock("../auth/authContext", () => ({ useAuth: () => ({ csrfToken: "test-csrf" }) }));

import DatasetCentrePage from "./DatasetCentrePage";

const dataset = {
  id: "dataset-1",
  name: "inventory.csv",
  file_format: "csv" as const,
  size_bytes: 120,
  row_count: 3,
  column_count: 2,
  processing_status: "ready",
  created_at: "2026-01-01T00:00:00Z",
  latest_analysis_id: "analysis-1",
  latest_analysis_status: "COMPLETED" as const,
};

function renderPage() {
  return renderToStaticMarkup(createElement(MemoryRouter, null, createElement(DatasetCentrePage)));
}

describe("Dataset Centre analysis integration", () => {
  beforeEach(() => {
    datasetHooks.useDatasets.mockReturnValue({
      isPending: false,
      isError: false,
      data: { items: [dataset], total: 1 },
    });
    datasetHooks.useDataset.mockReturnValue({ isPending: false, isError: false, data: undefined });
    datasetHooks.useDatasetPreview.mockReturnValue({ isPending: false, isError: false, data: undefined });
    datasetHooks.useDatasetProfile.mockReturnValue({ isPending: false, isError: false, data: undefined });
    datasetHooks.useDatasetAnalyses.mockReturnValue({
      isPending: false,
      isError: false,
      data: { items: [], total: 0 },
    });
    datasetHooks.useUploadDataset.mockReturnValue({ isPending: false, isSuccess: false, isError: false });
    datasetHooks.useDeleteDataset.mockReturnValue({ isPending: false, isError: false });
    datasetHooks.useCreateDatasetAnalysis.mockReturnValue({ isPending: false, isError: false, mutateAsync: vi.fn() });
  });

  it("offers per-dataset analysis and reopens the latest saved run", () => {
    const markup = renderPage();
    expect(markup).toContain("Analyse");
    expect(markup).toContain("Analysis complete");
    expect(markup).toContain('href="/data/analyses/analysis-1"');
  });

  it("shows analysis execution errors beside the catalogue", () => {
    datasetHooks.useCreateDatasetAnalysis.mockReturnValue({
      isPending: false,
      isError: true,
      error: new Error("The AXIS service is temporarily unavailable."),
      mutateAsync: vi.fn(),
    });
    expect(renderPage()).toContain("The AXIS service is temporarily unavailable.");
  });
});
