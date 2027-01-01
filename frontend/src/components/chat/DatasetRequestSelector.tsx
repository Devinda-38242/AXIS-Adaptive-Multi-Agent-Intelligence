import type { DatasetSummary } from "../../types/dataset";

interface DatasetRequestSelectorProps {
  items: DatasetSummary[];
  total: number;
  isPending: boolean;
  isError: boolean;
  search: string;
  errorMessage: string | null;
  selectedDatasetId: string;
  selectedDataset?: DatasetSummary;
  disabled: boolean;
  onSearch: (value: string) => void;
  onSelect: (datasetId: string) => void;
}

export default function DatasetRequestSelector({
  items,
  total,
  isPending,
  isError,
  search,
  errorMessage,
  selectedDatasetId,
  selectedDataset,
  disabled,
  onSearch,
  onSelect,
}: DatasetRequestSelectorProps) {
  return (
    <div className="axis-chat__dataset-picker">
      <label htmlFor="axis-chat-dataset">Dataset for this request</label>
      <input
        type="search"
        value={search}
        onChange={(event) => onSearch(event.target.value)}
        placeholder="Search your datasets"
        aria-label="Search available datasets"
        disabled={disabled}
      />
      <select
        id="axis-chat-dataset"
        value={selectedDatasetId}
        onChange={(event) => onSelect(event.target.value)}
        disabled={disabled}
        aria-describedby="axis-chat-dataset-status"
      >
        <option value="">No dataset</option>
        {selectedDataset && !items.some((dataset) => dataset.id === selectedDatasetId) && (
          <option value={selectedDatasetId}>{selectedDataset.name} ({selectedDataset.file_format.toUpperCase()})</option>
        )}
        {items.map((dataset) => (
          <option key={dataset.id} value={dataset.id}>
            {dataset.name} ({dataset.file_format.toUpperCase()})
          </option>
        ))}
      </select>
      <div id="axis-chat-dataset-status" className="axis-chat__dataset-status" role={isError ? "alert" : "status"}>
        {isPending && "Loading your datasets…"}
        {isError && errorMessage}
        {!isPending && !isError && total === 0 && (search
          ? "No matching datasets were found."
          : "Upload a dataset in Dataset Centre to use it here.")}
        {!isPending && !isError && total > 100 && "Showing the 100 most recent datasets."}
      </div>
      {selectedDataset && <div className="axis-chat__dataset-chip">
        <span>{selectedDataset.name} · {selectedDataset.file_format.toUpperCase()}</span>
        <button type="button" aria-label="Remove selected dataset" onClick={() => onSelect("")}>Remove</button>
      </div>}
    </div>
  );
}
