import { useCallback, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { ApiError } from "../api/client";
import { fetchCsrfToken, getCurrentUser, loginAccount, logoutAccount, registerAccount } from "../api/auth";
import type { AuthUser, LoginPayload, RegisterPayload } from "../types/auth";
import { AuthContext } from "./authContext";
import type { AuthContextValue, AuthStatus } from "./authContext";

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [status, setStatus] = useState<AuthStatus>("loading");
  const [user, setUser] = useState<AuthUser | null>(null);
  const [csrfToken, setCsrfToken] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const restore = useCallback(async () => {
    setStatus("loading");
    setError(null);
    try {
      const token = await fetchCsrfToken();
      setCsrfToken(token);
      const currentUser = await getCurrentUser();
      setUser(currentUser);
      setStatus("authenticated");
    } catch (cause) {
      setUser(null);
      if (cause instanceof ApiError && cause.status === 401) {
        setStatus("anonymous");
      } else {
        setStatus("error");
        setError(cause instanceof Error ? cause.message : "The AXIS account service is unavailable.");
      }
    }
  }, []);

  useEffect(() => {
    const task = window.setTimeout(() => { void restore(); }, 0);
    return () => window.clearTimeout(task);
  }, [restore]);

  useEffect(() => {
    const handleExpiredSession = () => {
      setUser(null);
      setStatus("anonymous");
      queryClient.clear();
    };
    window.addEventListener("axis-session-expired", handleExpiredSession);
    return () => window.removeEventListener("axis-session-expired", handleExpiredSession);
  }, [queryClient]);

  const signIn = useCallback(async (payload: LoginPayload) => {
    const token = csrfToken ?? await fetchCsrfToken();
    setCsrfToken(token);
    const currentUser = await loginAccount(payload, token);
    setUser(currentUser);
    setStatus("authenticated");
    setError(null);
  }, [csrfToken]);

  const signUp = useCallback(async (payload: RegisterPayload) => {
    const token = csrfToken ?? await fetchCsrfToken();
    setCsrfToken(token);
    const currentUser = await registerAccount(payload, token);
    setUser(currentUser);
    setStatus("authenticated");
    setError(null);
  }, [csrfToken]);

  const signOut = useCallback(async () => {
    const token = csrfToken ?? await fetchCsrfToken();
    await logoutAccount(token);
    setUser(null);
    setStatus("anonymous");
    queryClient.clear();
  }, [csrfToken, queryClient]);

  const value = useMemo<AuthContextValue>(() => ({
    status, user, csrfToken, error, signIn, signUp, signOut, restore,
  }), [status, user, csrfToken, error, signIn, signUp, signOut, restore]);

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
