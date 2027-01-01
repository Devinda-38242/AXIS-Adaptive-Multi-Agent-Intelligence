import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { deleteDataset, getDataset, getDatasetPreview, getDatasetProfile, listDatasets, uploadDataset } from "../api/datasets";
import type { DatasetFormat } from "../types/dataset";

export const datasetsKey = ["datasets"] as const;

export function useDatasets(options: { offset: number; search: string; fileFormat: DatasetFormat | ""; limit?: number }) {
  return useQuery({
    queryKey: [...datasetsKey, options],
    queryFn: ({ signal }) => listDatasets({ ...options, signal }),
    staleTime: 10_000,
  });
}

export function useDataset(datasetId: string | undefined) {
  return useQuery({
    queryKey: [...datasetsKey, datasetId, "details"],
    queryFn: ({ signal }) => getDataset(datasetId!, signal),
    enabled: Boolean(datasetId),
  });
}

export function useDatasetPreview(datasetId: string | undefined, offset: number) {
  return useQuery({
    queryKey: [...datasetsKey, datasetId, "preview", offset],
    queryFn: ({ signal }) => getDatasetPreview(datasetId!, offset, 25, signal),
    enabled: Boolean(datasetId),
  });
}

export function useDatasetProfile(datasetId: string | undefined) {
  return useQuery({
    queryKey: [...datasetsKey, datasetId, "profile"],
    queryFn: ({ signal }) => getDatasetProfile(datasetId!, signal),
    enabled: Boolean(datasetId),
  });
}

export function useUploadDataset() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ file, csrfToken }: { file: File; csrfToken: string }) => uploadDataset(file, csrfToken),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: datasetsKey }),
  });
}

export function useDeleteDataset() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ datasetId, csrfToken }: { datasetId: string; csrfToken: string }) => deleteDataset(datasetId, csrfToken),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: datasetsKey }),
  });
}
