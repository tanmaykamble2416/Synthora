import { useState, type ReactNode } from "react";
import { Link, NavLink, Outlet, useNavigate, useParams } from "react-router-dom";
import {
  Activity,
  ChevronsUpDown,
  FolderPlus,
  Library,
  LogOut,
  Menu,
  MessageSquareQuote,
  Moon,
  Search,
  Settings,
  Sun,
  X,
} from "lucide-react";
import { useAuth, useCurrentUser } from "@/auth/AuthProvider";
import { HealthIndicator } from "@/components/HealthIndicator";
import { Logo } from "@/components/Logo";
import { Button, Skeleton } from "@/components/ui";
import { useWorkspaces } from "@/features/workspaces/hooks";
import { WorkspaceDialog } from "@/features/workspaces/WorkspaceDialog";
import { cn } from "@/lib/format";
import { useTheme } from "@/lib/theme";

export function AppShell() {
  const [mobileOpen, setMobileOpen] = useState(false);
  return (
    <div className="flex h-full">
      <aside className="hidden w-64 shrink-0 border-r border-line bg-surface md:block">
        <Sidebar />
      </aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-40 md:hidden">
          <div className="absolute inset-0 bg-black/60" onClick={() => setMobileOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-72 border-r border-line bg-surface">
            <Sidebar onNavigate={() => setMobileOpen(false)} />
          </aside>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-12 items-center gap-3 border-b border-line bg-surface px-4 md:hidden">
          <Button variant="ghost" size="icon" aria-label="Open menu" onClick={() => setMobileOpen(true)}>
            <Menu className="h-4 w-4" />
          </Button>
          <Logo />
        </header>
        <main className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto max-w-6xl px-4 py-6 md:px-8 md:py-8">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}

function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const { workspaceId } = useParams();
  const user = useCurrentUser();
  const { logout } = useAuth();
  const [theme, toggleTheme] = useTheme();
  const navigate = useNavigate();
  const [dialogOpen, setDialogOpen] = useState(false);

  return (
    <div className="flex h-full flex-col">
      <div className="flex h-14 items-center justify-between px-4">
        <Link to="/" onClick={onNavigate}>
          <Logo />
        </Link>
        {onNavigate && (
          <Button variant="ghost" size="icon" aria-label="Close menu" onClick={onNavigate}>
            <X className="h-4 w-4" />
          </Button>
        )}
      </div>

      <div className="px-3">
        <WorkspaceSwitcher currentId={workspaceId} onNavigate={onNavigate} onCreate={() => setDialogOpen(true)} />
      </div>

      <nav className="mt-4 space-y-0.5 px-3">
        {workspaceId ? (
          <>
            <NavItem to={`/w/${workspaceId}`} end icon={<Library className="h-4 w-4" />} onClick={onNavigate}>
              Library
            </NavItem>
            <NavItem to={`/w/${workspaceId}/search`} icon={<Search className="h-4 w-4" />} onClick={onNavigate}>
              Search
            </NavItem>
            <NavItem to={`/w/${workspaceId}/ask`} icon={<MessageSquareQuote className="h-4 w-4" />} onClick={onNavigate}>
              Ask
            </NavItem>
            <NavItem to={`/w/${workspaceId}/jobs`} icon={<Activity className="h-4 w-4" />} onClick={onNavigate}>
              Jobs
            </NavItem>
          </>
        ) : (
          <p className="px-2 py-2 text-xs text-subtle">Select a workspace to browse papers, search and ask questions.</p>
        )}
      </nav>

      <div className="mt-auto space-y-1 border-t border-line p-3">
        <HealthIndicator />
        <NavItem to="/settings" icon={<Settings className="h-4 w-4" />} onClick={onNavigate}>
          Account
        </NavItem>
        <div className="flex items-center gap-2 rounded-md px-2 py-2">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-accent-soft text-xs font-semibold text-accent">
            {(user.full_name || user.email).charAt(0).toUpperCase()}
          </div>
          <div className="min-w-0 flex-1 leading-tight">
            <div className="truncate text-xs font-medium">{user.full_name || "Researcher"}</div>
            <div className="truncate text-[11px] text-subtle">{user.email}</div>
          </div>
          <Button variant="ghost" size="icon" aria-label="Toggle theme" title="Toggle theme" onClick={toggleTheme}>
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
          <Button variant="ghost" size="icon" aria-label="Sign out" title="Sign out" onClick={logout}>
            <LogOut className="h-4 w-4" />
          </Button>
        </div>
      </div>

      <WorkspaceDialog
        open={dialogOpen}
        onClose={() => setDialogOpen(false)}
        onSaved={(ws) => {
          onNavigate?.();
          navigate(`/w/${ws.id}`);
        }}
      />
    </div>
  );
}

function NavItem({ to, icon, children, end, onClick }: { to: string; icon: ReactNode; children: ReactNode; end?: boolean; onClick?: (() => void) | undefined }) {
  return (
    <NavLink
      to={to}
      end={end}
      onClick={onClick}
      className={({ isActive }) =>
        cn(
          "flex items-center gap-2.5 rounded-md px-2 py-1.5 text-sm transition-colors",
          isActive ? "bg-accent-soft font-medium text-accent" : "text-muted hover:bg-surface-2 hover:text-fg",
        )
      }
    >
      {icon}
      {children}
    </NavLink>
  );
}

function WorkspaceSwitcher({ currentId, onNavigate, onCreate }: { currentId: string | undefined; onNavigate: (() => void) | undefined; onCreate: () => void }) {
  const { data, isLoading, isError } = useWorkspaces();
  const [open, setOpen] = useState(false);
  const current = data?.items.find((w) => w.id === currentId);

  if (isLoading) return <Skeleton className="h-10 w-full" />;
  return (
    <div className="relative">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 rounded-lg border border-line bg-surface-2 px-2.5 py-2 text-left hover:border-subtle"
        aria-expanded={open}
        aria-label={`Switch workspace (current: ${current?.name ?? "none"})`}
      >
        <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded bg-surface-3 text-[11px] font-semibold">
          {(current?.name ?? "W").charAt(0).toUpperCase()}
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-[10px] tracking-wide text-subtle uppercase">Workspace</div>
          <div className="truncate text-sm font-medium">{current?.name ?? (isError ? "Unavailable" : "Choose workspace")}</div>
        </div>
        <ChevronsUpDown className="h-4 w-4 text-subtle" />
      </button>
      {open && (
        <>
          <div className="fixed inset-0 z-10" onClick={() => setOpen(false)} />
          <div className="absolute top-full right-0 left-0 z-20 mt-1 max-h-80 overflow-y-auto rounded-lg border border-line bg-surface p-1 shadow-xl">
            {data?.items.length === 0 && <div className="px-2 py-2 text-xs text-subtle">No workspaces yet.</div>}
            {data?.items.map((ws) => (
              <Link
                key={ws.id}
                to={`/w/${ws.id}`}
                onClick={() => {
                  setOpen(false);
                  onNavigate?.();
                }}
                className={cn("block truncate rounded-md px-2 py-1.5 text-sm hover:bg-surface-2", ws.id === currentId && "text-accent")}
              >
                {ws.name}
              </Link>
            ))}
            <div className="my-1 border-t border-line" />
            <button
              className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-sm text-muted hover:bg-surface-2 hover:text-fg"
              onClick={() => {
                setOpen(false);
                onCreate();
              }}
            >
              <FolderPlus className="h-4 w-4" /> New workspace
            </button>
            <Link
              to="/workspaces"
              onClick={() => {
                setOpen(false);
                onNavigate?.();
              }}
              className="flex items-center gap-2 rounded-md px-2 py-1.5 text-sm text-muted hover:bg-surface-2 hover:text-fg"
            >
              <Library className="h-4 w-4" /> Manage workspaces
            </Link>
          </div>
        </>
      )}
    </div>
  );
}
