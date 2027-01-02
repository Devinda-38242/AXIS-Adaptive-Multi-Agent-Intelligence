import { useQuery } from "@tanstack/react-query";
import { getAgentCentre } from "../api/agents";

export function useAgentCentre() {
  return useQuery({
    queryKey: ["agent-centre"],
    queryFn: ({ signal }) => getAgentCentre(signal),
    staleTime: 30_000,
    refetchInterval: 60_000,
    retry: false,
  });
}
