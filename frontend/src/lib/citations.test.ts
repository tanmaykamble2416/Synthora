import { describe, expect, it } from "vitest";
import { segmentAnswer } from "./citations";

const known = new Set(["S1", "S2"]);

describe("segmentAnswer", () => {
  it("splits canonical markers into citation segments", () => {
    expect(segmentAnswer("A is true [S1]. B too [S2][S1].", known)).toEqual([
      { kind: "text", text: "A is true " },
      { kind: "cite", label: "S1" },
      { kind: "text", text: ". B too " },
      { kind: "cite", label: "S2" },
      { kind: "cite", label: "S1" },
      { kind: "text", text: "." },
    ]);
  });

  it("leaves unknown labels and ordinary brackets as text", () => {
    expect(segmentAnswer("See [S9] and [1].", known)).toEqual([{ kind: "text", text: "See [S9] and [1]." }]);
  });

  it("never interprets HTML", () => {
    const segs = segmentAnswer("<img src=x onerror=alert(1)> [S1]", known);
    expect(segs[0]).toEqual({ kind: "text", text: "<img src=x onerror=alert(1)> " });
  });

  it("handles answers without markers and empty answers", () => {
    expect(segmentAnswer("plain", known)).toEqual([{ kind: "text", text: "plain" }]);
    expect(segmentAnswer("", known)).toEqual([]);
  });
});
