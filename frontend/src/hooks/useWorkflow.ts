import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { getWorkflowDetails, getWorkflowStatus, resumeWorkflow } from "../api/workflows";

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
  });
}

export function useResumeWorkflow() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ workflowId, csrfToken }: { workflowId: string; csrfToken: string }) => resumeWorkflow(workflowId, csrfToken),
    onSuccess: (_result, variables) => queryClient.invalidateQueries({ queryKey: ["workflow", variables.workflowId] }),
  });
}
