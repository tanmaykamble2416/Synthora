export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="relative flex items-center gap-2.5">
      <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-accent to-info text-accent-fg shadow-lg shadow-accent/20">
        <svg viewBox="0 0 32 32" className="h-5 w-5" aria-hidden>
          <path d="M10 21c1.5 1.5 3.6 2 6 2 3.3 0 6-1.6 6-4.3 0-5.4-11.6-3-11.6-8.2C10.4 8.2 12.7 7 15.6 7c2 0 3.8.5 5.2 1.6" fill="none" stroke="currentColor" strokeWidth="2.8" strokeLinecap="round" />
        </svg>
      </div>
      {!compact && (
        <div className="leading-tight">
          <div className="text-sm font-semibold tracking-[0.18em]">SYNTHORA</div>
          <div className="text-[10px] text-subtle">Research Intelligence</div>
        </div>
      )}
    </div>
  );
}
