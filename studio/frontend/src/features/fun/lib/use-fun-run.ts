// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useState } from "react";
import {
  fetchFunJob,
  planMoeify,
  planArchitecture,
  planAbliterate,
  planDequantize,
  planLoopify,
  runAbliterate,
  runArchitecture,
  runDequantize,
  runLoopify,
  runMoeify,
  type FunJob,
  type FunJson,
} from "../api/fun-api";

export type PlanFn = (body: Record<string, any>) => Promise<FunJson>;
export type RunFn = (body: Record<string, any>) => Promise<FunJob>;

export function useFunRun(
  planFn: PlanFn,
  runFn: RunFn,
): {
  plan: FunJson | null;
  planError: string | null;
  planning: boolean;
  running: boolean;
  job: FunJob | null;
  result: Record<string, any> | null;
  runError: string | null;
  makePlan: (body: Record<string, any>) => Promise<void>;
  startRun: (body: Record<string, any>) => Promise<void>;
  clear: () => void;
} {
  const [plan, setPlan] = useState<FunJson | null>(null);
  const [planError, setPlanError] = useState<string | null>(null);
  const [planning, setPlanning] = useState(false);
  const [running, setRunning] = useState(false);
  const [job, setJob] = useState<FunJob | null>(null);
  const [result, setResult] = useState<Record<string, any> | null>(null);
  const [runError, setRunError] = useState<string | null>(null);

  const makePlan = async (body: Record<string, any>) => {
    setPlanning(true);
    setPlanError(null);
    setResult(null);
    setJob(null);
    try {
      setPlan(await planFn(body));
    } catch (failure) {
      setPlan(null);
      setPlanError(
        failure instanceof Error ? failure.message : "Could not plan this tool.",
      );
    } finally {
      setPlanning(false);
    }
  };

  const startRun = async (body: Record<string, any>) => {
    if (!plan || !plan.runnable) return;
    setRunning(true);
    setRunError(null);
    setJob(null);
    try {
      const created = await runFn(body);
      const finished = await waitForFunJob(created.job_id, (next) => setJob(next));
      setJob(finished);
      if (finished.status === "failed") {
        setRunError(finished.error || "The fun job failed.");
      } else {
        setResult((finished.result ?? null) as Record<string, any> | null);
      }
    } catch (failure) {
      setRunError(
        failure instanceof Error ? failure.message : "Could not start the run.",
      );
    } finally {
      setRunning(false);
    }
  };

  const clear = () => {
    setPlan(null);
    setPlanError(null);
    setResult(null);
    setJob(null);
    setRunError(null);
  };

  return {
    plan,
    planError,
    planning,
    running,
    job,
    result,
    runError,
    makePlan,
    startRun,
    clear,
  };
}

export async function waitForFunJob(
  jobId: string,
  onUpdate: (job: FunJob) => void,
  intervalMs = 1500,
): Promise<FunJob> {
  for (;;) {
    const job = await fetchFunJob(jobId);
    onUpdate(job);
    if (job.status !== "running") return job;
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}

export function planMoeifyApi(body: Record<string, any>) {
  return planMoeify(body);
}

export function runMoeifyApi(body: Record<string, any>) {
  return runMoeify(body);
}

export function planArchitectureApi(body: Record<string, any>) {
  return planArchitecture(body);
}

export function runArchitectureApi(body: Record<string, any>) {
  return runArchitecture(body);
}

export function planAbliterateApi(body: Record<string, any>) {
  return planAbliterate(body);
}

export function runAbliterateApi(body: Record<string, any>) {
  return runAbliterate(body);
}

export function planDequantizeApi(body: Record<string, any>) {
  return planDequantize(body);
}

export function runDequantizeApi(body: Record<string, any>) {
  return runDequantize(body);
}

export function planLoopifyApi(body: Record<string, any>) {
  return planLoopify(body);
}

export function runLoopifyApi(body: Record<string, any>) {
  return runLoopify(body);
}
