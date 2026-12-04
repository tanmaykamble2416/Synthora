import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Link, Navigate, Route, Routes } from "react-router-dom";
import { ApiError } from "@/api/client";
import { AuthProvider } from "@/auth/AuthProvider";
import { RedirectIfAuthenticated, RequireAuth } from "@/auth/RequireAuth";
import { ToastProvider } from "@/components/Toaster";
import { EmptyState } from "@/components/ui";
import { AppShell } from "@/layout/AppShell";
import { AskPage } from "@/pages/AskPage";
import { LoginPage, RegisterPage } from "@/pages/AuthPages";
import { JobsPage } from "@/pages/JobsPage";
import { LibraryPage } from "@/pages/LibraryPage";
import { PaperDetailPage } from "@/pages/PaperDetailPage";
import { SearchPage } from "@/pages/SearchPage";
import { SettingsPage } from "@/pages/SettingsPage";
import { HomeRedirect, WorkspacesPage } from "@/pages/WorkspacesPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 15_000,
      refetchOnWindowFocus: false,
      // Retry only transient failures; 4xx answers are final.
      retry: (count, error) => !(error instanceof ApiError && error.status >= 400 && error.status < 500) && count < 2,
    },
    mutations: { retry: false },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <ToastProvider>
        <BrowserRouter>
          <AuthProvider>
            <Routes>
              <Route path="/login" element={<RedirectIfAuthenticated><LoginPage /></RedirectIfAuthenticated>} />
              <Route path="/register" element={<RedirectIfAuthenticated><RegisterPage /></RedirectIfAuthenticated>} />
              <Route element={<RequireAuth><AppShell /></RequireAuth>}>
                <Route index element={<HomeRedirect />} />
                <Route path="workspaces" element={<WorkspacesPage />} />
                <Route path="settings" element={<SettingsPage />} />
                <Route path="w/:workspaceId">
                  <Route index element={<LibraryPage />} />
                  <Route path="papers/:paperId" element={<PaperDetailPage />} />
                  <Route path="search" element={<SearchPage />} />
                  <Route path="ask" element={<AskPage />} />
                  <Route path="jobs" element={<JobsPage />} />
                </Route>
                <Route
                  path="*"
                  element={<EmptyState title="Page not found" action={<Link to="/" className="text-accent hover:underline">Go home</Link>} />}
                />
              </Route>
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </AuthProvider>
        </BrowserRouter>
      </ToastProvider>
    </QueryClientProvider>
  );
}
