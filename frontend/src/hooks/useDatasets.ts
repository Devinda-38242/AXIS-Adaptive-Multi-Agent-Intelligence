import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { createDatasetAnalysis, deleteDataset, getDataset, getDatasetAnalyses, getDatasetAnalysis, getDatasetAnalysisSummary, getDatasetPreview, getDatasetProfile, listDatasets, resumeDatasetAnalysis, uploadDataset } from "../api/datasets";
import type { DatasetFormat } from "../types/dataset";

export const datasetsKey = ["datasets"] as const;

export function useDatasets(options: { offset: number; search: string; fileFormat: DatasetFormat | ""; limit?: number; refetchIntervalMs?: number }) {
  const { refetchIntervalMs, ...requestOptions } = options;
  return useQuery({
    queryKey: [...datasetsKey, requestOptions],
    queryFn: ({ signal }) => listDatasets({ ...requestOptions, signal }),
    staleTime: 10_000,
    refetchInterval: refetchIntervalMs ?? false,
  });
}

export function useDatasetAnalysisSummary() {
  return useQuery({
    queryKey: ["dataset-analysis-summary"],
    queryFn: ({ signal }) => getDatasetAnalysisSummary(signal),
    staleTime: 60_000,
    refetchInterval: 60_000,
    retry: false,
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

export function useDatasetAnalyses(datasetId: string | undefined) {
  return useQuery({
    queryKey: [...datasetsKey, datasetId, "analyses"],
    queryFn: ({ signal }) => getDatasetAnalyses(datasetId!, { signal }),
    enabled: Boolean(datasetId),
    refetchInterval: (query) => query.state.data?.items.some((run) => ["PENDING", "RUNNING"].includes(run.status)) ? 3_000 : false,
  });
}

export function useDatasetAnalysis(analysisId: string | undefined) {
  return useQuery({
    queryKey: ["dataset-analysis", analysisId],
    queryFn: ({ signal }) => getDatasetAnalysis(analysisId!, signal),
    enabled: Boolean(analysisId),
    refetchInterval: (query) => ["PENDING", "RUNNING"].includes(query.state.data?.status ?? "") ? 2_000 : false,
    retry: false,
  });
}

export function useCreateDatasetAnalysis() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ datasetId, csrfToken }: { datasetId: string; csrfToken: string }) => createDatasetAnalysis(datasetId, csrfToken),
    onSuccess: (run, variables) => {
      queryClient.setQueryData(["dataset-analysis", run.id], run);
      void queryClient.invalidateQueries({ queryKey: [...datasetsKey, variables.datasetId, "analyses"] });
      void queryClient.invalidateQueries({ queryKey: datasetsKey });
    },
  });
}

export function useResumeDatasetAnalysis() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ analysisId, csrfToken }: { analysisId: string; csrfToken: string }) => resumeDatasetAnalysis(analysisId, csrfToken),
    onSuccess: (run) => {
      queryClient.setQueryData(["dataset-analysis", run.id], run);
      void queryClient.invalidateQueries({ queryKey: [...datasetsKey, run.dataset_id, "analyses"] });
    },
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
