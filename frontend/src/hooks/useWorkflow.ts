import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { getWorkflowDetails, getWorkflowStatus, listWorkflows, resumeWorkflow } from "../api/workflows";
import type { WorkflowStatus } from "../types/workflow";

export function useWorkflows(options: { offset: number; limit: number; status: WorkflowStatus | ""; search: string; activeRefreshIntervalMs?: number }) {
  const { activeRefreshIntervalMs = 10_000, ...requestOptions } = options;
  return useQuery({
    queryKey: ["workflows", requestOptions],
    queryFn: ({ signal }) => listWorkflows({ ...requestOptions, signal }),
    staleTime: 5_000,
    retry: false,
    refetchInterval: (query) => query.state.data?.status_counts.some((item) => ["RUNNING", "RETRYING"].includes(item.status) && item.count > 0) ? activeRefreshIntervalMs : false,
  });
}

export function useWorkflowStatus(workflowId: string | undefined) {
  return useQuery({
    queryKey: ["workflow", workflowId, "status"],
    queryFn: ({ signal }) => getWorkflowStatus(workflowId!, signal),
    enabled: Boolean(workflowId),
    staleTime: 5_000,
    refetchInterval: (query) => ["PENDING", "RUNNING", "RETRYING"].includes(query.state.data?.status ?? "") ? 5_000 : false,
    retry: false,
  });
}

export function useWorkflowDetails(workflowId: string | undefined) {
  return useQuery({
    queryKey: ["workflow", workflowId, "details"],
    queryFn: ({ signal }) => getWorkflowDetails(workflowId!, signal),
    enabled: Boolean(workflowId),
    staleTime: 5_000,
    retry: false,
    refetchInterval: (query) => ["PENDING", "RUNNING", "RETRYING"].includes(query.state.data?.status ?? "") ? 5_000 : false,
  });
}

export function useResumeWorkflow() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ workflowId, csrfToken }: { workflowId: string; csrfToken: string }) => resumeWorkflow(workflowId, csrfToken),
    onSuccess: (_result, variables) => {
      void queryClient.invalidateQueries({ queryKey: ["workflow", variables.workflowId] });
      void queryClient.invalidateQueries({ queryKey: ["workflows"] });
    },
  });
}
