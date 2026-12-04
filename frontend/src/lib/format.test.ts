import { describe, expect, it } from "vitest";
import { formatBytes, formatRelative, pageRange, paperDisplayTitle } from "./format";

describe("format helpers", () => {
  it("formats bytes", () => {
    expect(formatBytes(500)).toBe("500 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatBytes(25 * 1024 * 1024)).toBe("25.0 MB");
  });

  it("formats page ranges", () => {
    expect(pageRange(3, 3)).toBe("p. 3");
    expect(pageRange(3, 5)).toBe("pp. 3–5");
  });

  it("falls back to filename when title is empty", () => {
    expect(paperDisplayTitle({ title: "  ", original_filename: "a.pdf" })).toBe("a.pdf");
    expect(paperDisplayTitle({ title: "Attention", original_filename: "a.pdf" })).toBe("Attention");
  });

  it("formats relative times", () => {
    const now = Date.parse("2026-11-19T12:00:00Z");
    expect(formatRelative("2026-11-19T11:59:30Z", now)).toBe("30s ago");
    expect(formatRelative("2026-11-19T11:00:00Z", now)).toBe("1h ago");
    expect(formatRelative(null, now)).toBe("—");
  });
});
