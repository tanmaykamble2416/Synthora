import { useQuery } from "@tanstack/react-query";
import { healthApi } from "@/api/endpoints";
import { qk } from "@/api/queryKeys";
import { cn } from "@/lib/format";

type Probe = { ok: boolean; label: string; detail: string };

/** Polls the public health endpoints. `Promise.allSettled` never rejects, so one failing probe
 *  doesn't hide the others. */
async function probeAll(): Promise<Probe[]> {
  const [api, db, emb, grobid] = await Promise.allSettled([healthApi.live(), healthApi.db(), healthApi.embeddings(), healthApi.grobid()]);
  return [
    { ok: api.status === "fulfilled", label: "API", detail: api.status === "fulfilled" ? `v${api.value.version} · ${api.value.environment}` : "unreachable" },
    { ok: db.status === "fulfilled", label: "Database", detail: db.status === "fulfilled" ? `pgvector ${db.value.pgvector_version}` : "unavailable" },
    {
      ok: emb.status === "fulfilled",
      label: "Embeddings",
      detail: emb.status === "fulfilled" ? `${emb.value.model} (${emb.value.loaded ? "loaded" : "lazy"})` : "model unavailable",
    },
    {
      ok: grobid.status === "fulfilled",
      label: "GROBID",
      detail: grobid.status === "fulfilled" ? grobid.value.status : "unreachable (page fallback)",
    },
  ];
}

export function HealthIndicator() {
  const { data, isLoading } = useQuery({ queryKey: qk.health, queryFn: probeAll, refetchInterval: 30_000, staleTime: 20_000 });
  const allOk = data?.every((p) => p.ok) ?? false;
  const apiDown = data ? !data[0]?.ok : false;
  return (
    <div className="group relative">
      <div className="flex items-center gap-2 rounded-md px-2 py-1.5 text-xs text-muted">
        <span
          className={cn(
            "h-2 w-2 rounded-full",
            isLoading ? "bg-subtle" : apiDown ? "bg-danger" : allOk ? "bg-success" : "bg-warn",
          )}
        />
        {isLoading ? "Checking services…" : apiDown ? "API offline" : allOk ? "All systems operational" : "Degraded services"}
      </div>
      {data && (
        <div className="invisible absolute bottom-full left-0 z-20 mb-2 w-60 rounded-lg border border-line bg-surface p-3 opacity-0 shadow-xl transition group-hover:visible group-hover:opacity-100">
          {data.map((p) => (
            <div key={p.label} className="flex items-center justify-between gap-2 py-1 text-xs">
              <span className="flex items-center gap-2">
                <span className={cn("h-1.5 w-1.5 rounded-full", p.ok ? "bg-success" : "bg-danger")} />
                {p.label}
              </span>
              <span className="truncate text-subtle">{p.detail}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
