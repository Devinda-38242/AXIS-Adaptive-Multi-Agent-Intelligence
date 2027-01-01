import { useQuery } from "@tanstack/react-query";
import { fetchBackendHealth, type BackendHealth } from "../api/health";

export const backendHealthKey = ["backend-health"] as const;

export function useBackendHealth() {
  const query = useQuery({
    queryKey: backendHealthKey,
    queryFn: ({ signal }) => fetchBackendHealth(signal),
    staleTime: 20_000,
    refetchInterval: 30_000,
    refetchOnWindowFocus: true,
    retry: false,
  });
  const health: BackendHealth = query.isError
    ? { state: "error" }
    : query.data
    ? { ...query.data, state: "connected", checkedAt: new Date(query.dataUpdatedAt).toISOString() }
    : query.isPending
      ? { state: "checking" }
      : { state: "unavailable" };
  return { ...query, health };
}
