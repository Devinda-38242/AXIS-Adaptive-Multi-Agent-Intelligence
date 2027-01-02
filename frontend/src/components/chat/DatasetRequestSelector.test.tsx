import { createElement } from "react";
import type { ReactElement, ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import DatasetRequestSelector from "./DatasetRequestSelector";

const csv = {
  id: "dataset-csv",
  name: "sales.csv",
  file_format: "csv" as const,
  size_bytes: 128,
  row_count: 3,
  column_count: 2,
  processing_status: "ready",
  created_at: "2026-01-01T00:00:00Z",
  latest_analysis_id: null,
  latest_analysis_status: null,
};
const xlsx = { ...csv, id: "dataset-xlsx", name: "orders.xlsx", file_format: "xlsx" as const };

function renderSelector(overrides: Partial<Parameters<typeof DatasetRequestSelector>[0]> = {}) {
  const props = {
    items: [csv, xlsx],
    total: 2,
    isPending: false,
    isError: false,
    search: "",
    errorMessage: null,
    selectedDatasetId: "",
    disabled: false,
    onSearch: vi.fn(),
    onSelect: vi.fn(),
    ...overrides,
  };
  return {
    markup: renderToStaticMarkup(createElement(DatasetRequestSelector, props)),
    props,
    tree: DatasetRequestSelector(props),
  };
}

describe("AI Workspace dataset selector", () => {
  it("lists existing CSV and XLSX datasets and allows selecting one", () => {
    const { markup, props, tree } = renderSelector();
    const children = tree.props.children as ReactNode[];
    const select = children[2] as ReactElement<{ onChange: (event: { target: { value: string } }) => void }>;

    expect(markup).toContain("sales.csv (CSV)");
    expect(markup).toContain("orders.xlsx (XLSX)");
    select.props.onChange({ target: { value: xlsx.id } });
    expect(props.onSelect).toHaveBeenCalledWith(xlsx.id);
  });

  it("shows the selected dataset and supports removing it", () => {
    const { markup, props, tree } = renderSelector({
      selectedDatasetId: csv.id,
      selectedDataset: csv,
    });
    const children = tree.props.children as ReactNode[];
    const chip = children.at(-1) as ReactElement<{ children: ReactNode }>;
    const chipChildren = chip.props.children as ReactNode[];
    const remove = chipChildren[1] as ReactElement<{ onClick: () => void }>;

    expect(markup).toContain("Remove selected dataset");
    expect(markup).toContain("sales.csv · CSV");
    remove.props.onClick();
    expect(props.onSelect).toHaveBeenCalledWith("");
  });

  it("reports loading, empty and expired-session errors accessibly", () => {
    expect(renderSelector({ isPending: true }).markup).toContain("Loading your datasets");
    expect(renderSelector({ items: [], total: 0 }).markup).toContain("Upload a dataset in Dataset Centre");
    const expired = renderSelector({
      isError: true,
      errorMessage: "Your session expired. Sign in again to load datasets.",
    }).markup;
    expect(expired).toContain('role="alert"');
    expect(expired).toContain("session expired");
  });
});
