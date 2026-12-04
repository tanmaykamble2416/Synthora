import { RotateCw } from "lucide-react";
import { describeError, errorHint } from "@/api/errors";
import { Alert, Button } from "./ui";

/** Renders any thrown error (ApiError or not) with the backend's code and an optional retry. */
export function ErrorState({ error, onRetry, className }: { error: unknown; onRetry?: () => void; className?: string }) {
  const { title, message, code } = describeError(error);
  const hint = errorHint(error);
  return (
    <Alert
      tone="danger"
      title={title}
      className={className}
      action={
        onRetry && (
          <Button variant="outline" size="sm" icon={<RotateCw className="h-3.5 w-3.5" />} onClick={onRetry}>
            Retry
          </Button>
        )
      }
    >
      <span>{message}</span>
      {hint && hint !== message && <span className="mt-1 block text-xs text-muted">{hint}</span>}
      {code && <span className="mt-1 block font-mono text-[11px] text-subtle">{code}</span>}
    </Alert>
  );
}
