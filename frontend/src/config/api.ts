/** API origin only; endpoint paths are defined by the service modules. */
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL?.trim() || "";
export const API_TIMEOUT_MS = 15_000;
