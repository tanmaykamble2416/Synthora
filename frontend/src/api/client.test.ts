import { describe, expect, it } from "vitest";
import { ApiError, buildUrl, toApiError } from "./client";

describe("buildUrl", () => {
  it("prefixes /api/v1 and drops empty query values", () => {
    expect(buildUrl("/papers/x/jobs", { limit: 20, offset: 0, kind: undefined, q: "" })).toBe(
      "/api/v1/papers/x/jobs?limit=20&offset=0",
    );
    expect(buildUrl("/search")).toBe("/api/v1/search");
  });
});

describe("toApiError", () => {
  it("uses the backend error envelope", () => {
    const err = toApiError(409, { error: { code: "JOB_CONFLICT", message: "busy" } }, "Conflict");
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe("JOB_CONFLICT");
    expect(err.message).toBe("busy");
  });

  it("treats a bodiless 502 as backend unreachable", () => {
    expect(toApiError(502, null, "Bad Gateway").code).toBe("BACKEND_UNREACHABLE");
    // Vite's proxy answers 500 with an empty body when the API refuses the connection.
    expect(toApiError(500, null, "Internal Server Error").code).toBe("BACKEND_UNREACHABLE");
  });

  it("prefers the envelope over the unreachable fallback for 503", () => {
    expect(toApiError(503, { error: { code: "LLM_UNAVAILABLE", message: "down" } }, "").code).toBe("LLM_UNAVAILABLE");
  });
});
