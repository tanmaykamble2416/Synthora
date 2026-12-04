/**
 * Authentication state.
 *
 * The backend issues a short-lived JWT (ACCESS_TOKEN_EXPIRE_MINUTES, default 30) and has NO
 * refresh endpoint, so: we store the token with its expiry, schedule a logout at expiry, and
 * any 401 from an authenticated call logs out (client.ts → tokenStore.onUnauthorized).
 *
 * TS concept: a discriminated union for the state machine — `status` decides which fields exist,
 * so a component can't read `user` while status is "loading".
 */

import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { tokenStore } from "@/api/client";
import { authApi, usersApi } from "@/api/endpoints";
import type { UserCreate, UserRead } from "@/api/types";

type AuthState =
  | { status: "loading" }
  | { status: "anonymous"; reason?: "expired" | "signed_out" }
  | { status: "authenticated"; user: UserRead };

interface AuthApi {
  state: AuthState;
  login: (email: string, password: string) => Promise<void>;
  register: (data: UserCreate) => Promise<void>;
  logout: () => void;
  setUser: (user: UserRead) => void;
}

const AuthContext = createContext<AuthApi | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [state, setState] = useState<AuthState>(() => (tokenStore.get() ? { status: "loading" } : { status: "anonymous" }));

  const endSession = useCallback(
    (reason: "expired" | "signed_out") => {
      tokenStore.clear();
      queryClient.clear(); // never show one user's cached data to the next
      setState({ status: "anonymous", reason });
    },
    [queryClient],
  );

  // Validate a stored token on startup by loading /users/me.
  useEffect(() => {
    if (state.status !== "loading") return;
    let cancelled = false;
    usersApi
      .me()
      .then((user) => !cancelled && setState({ status: "authenticated", user }))
      .catch(() => !cancelled && endSession("expired"));
    return () => {
      cancelled = true;
    };
  }, [state.status, endSession]);

  // Any 401 anywhere → logged out.
  useEffect(() => tokenStore.onUnauthorized(() => endSession("expired")), [endSession]);

  // Proactive logout at token expiry (no refresh tokens on the backend).
  useEffect(() => {
    if (state.status !== "authenticated") return;
    const expiresAt = tokenStore.expiresAt();
    if (!expiresAt) return;
    const timer = window.setTimeout(() => endSession("expired"), Math.max(0, expiresAt - Date.now()));
    return () => window.clearTimeout(timer);
  }, [state, endSession]);

  const login = useCallback(async (email: string, password: string) => {
    const token = await authApi.login(email, password);
    tokenStore.set(token.access_token, token.expires_in);
    const user = await usersApi.me();
    setState({ status: "authenticated", user });
  }, []);

  const register = useCallback(
    async (data: UserCreate) => {
      await authApi.register(data);
      await login(data.email, data.password);
    },
    [login],
  );

  const logout = useCallback(() => endSession("signed_out"), [endSession]);
  const setUser = useCallback((user: UserRead) => setState({ status: "authenticated", user }), []);

  const value = useMemo<AuthApi>(() => ({ state, login, register, logout, setUser }), [state, login, register, logout, setUser]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthApi {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside <AuthProvider>");
  return ctx;
}

/** For components rendered only under <RequireAuth>: returns the user without null checks. */
export function useCurrentUser(): UserRead {
  const { state } = useAuth();
  if (state.status !== "authenticated") throw new Error("useCurrentUser used outside an authenticated route");
  return state.user;
}
