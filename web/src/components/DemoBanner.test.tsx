import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DemoBanner } from "./DemoBanner";

const DEMO_TEXT = "Demo mode: no machine learning model was run.";
const UNKNOWN_TEXT = /Model status unknown: results may come from demo mode/;

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function stubFetch(result: unknown) {
  const fetchMock = vi.fn((url?: unknown) => {
    void url;
    return result instanceof Error ? Promise.reject(result) : Promise.resolve(result);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function jsonResponse(body: unknown, ok = true) {
  return { ok, json: () => Promise.resolve(body) };
}

async function expectUnknownFor(response: unknown) {
  stubFetch(response);
  render(<DemoBanner />);
  expect(await screen.findByText(UNKNOWN_TEXT)).toBeTruthy();
  cleanup();
}

describe("DemoBanner", () => {
  it("says no model was run when the API reports stubs", async () => {
    const fetchMock = stubFetch(jsonResponse({ stubs: true }));
    render(<DemoBanner />);
    expect(await screen.findByText(DEMO_TEXT)).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain("not an analysis of your photo");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/health");
  });

  it("keeps an empty status region when the models are real", async () => {
    const fetchMock = stubFetch(jsonResponse({ stubs: false }));
    render(<DemoBanner />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(screen.getByRole("status").textContent).toBe("");
  });

  it("keeps an empty status region while loading", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<DemoBanner />);
    expect(screen.getByRole("status").textContent).toBe("");
  });

  it("says the status is unknown when the request fails", async () => {
    await expectUnknownFor(new Error("network down"));
  });

  it("says the status is unknown for an error status", async () => {
    await expectUnknownFor(jsonResponse({ stubs: true }, false));
  });

  it("says the status is unknown for a body without stubs, a null body, or stubs that is not a boolean", async () => {
    await expectUnknownFor(jsonResponse({ status: "ok" }));
    await expectUnknownFor(jsonResponse(null));
    await expectUnknownFor(jsonResponse({ stubs: "true" }));
  });

  it("says the status is unknown when the body is not JSON", async () => {
    await expectUnknownFor({ ok: true, json: () => Promise.reject(new Error("bad json")) });
  });

  it("gives up after 8 seconds when the API never answers", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_url: unknown, init?: { signal?: AbortSignal }) =>
          new Promise((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
          }),
      ),
    );
    render(<DemoBanner />);
    expect(screen.getByRole("status").textContent).toBe("");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8000);
    });
    expect(screen.getByText(UNKNOWN_TEXT)).toBeTruthy();
  });
});
