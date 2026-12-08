"use client";

import { useEffect, useState } from "react";

const HEALTH_TIMEOUT_MS = 8000;

type Status = "loading" | "demo" | "real" | "unknown";

async function readStatus(signal: AbortSignal): Promise<Status> {
  try {
    const response = await fetch("/api/health", { signal, cache: "no-store" });
    if (!response.ok) return "unknown";
    const body: unknown = await response.json();
    const stubs = (body as { stubs?: unknown } | null)?.stubs;
    if (typeof stubs !== "boolean") return "unknown";
    return stubs ? "demo" : "real";
  } catch {
    return "unknown";
  }
}

/** A persistent notice, above every page, when the results come from demo mode (or when that is unknown). */
export function DemoBanner() {
  const [status, setStatus] = useState<Status>("loading");
  useEffect(() => {
    let current = true;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
    void readStatus(controller.signal).then((result) => {
      if (current) setStatus(result);
    });
    return () => {
      current = false;
      clearTimeout(timer);
      controller.abort();
    };
  }, []);

  // The status region is always there (empty until there is something to say), so screen readers announce the text.
  return (
    <div className="demo-banner" role="status">
      {status === "loading" || status === "real" ? null : status === "demo" ? (
        <>
          <strong>Demo mode: no machine learning model was run.</strong> Every result on this site is a fixed
          sample, not an analysis of your photo.
        </>
      ) : (
        <strong>
          Model status unknown: results may come from demo mode, where no machine learning model was run.
        </strong>
      )}
    </div>
  );
}
