// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export type FunJson = Record<string, any>;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await authFetch(`/api/fun${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
  return (await response.json()) as T;
}

export interface FunCapabilities {
  features: Array<{
    id: string;
    label: string;
    available: boolean;
    prompt_direction_available?: boolean;
  }>;
  torch_available: boolean;
  safetensors_available: boolean;
  transformers_available: boolean;
  loop_amount_options: number[];
}

export interface FunJob {
  job_id: string;
  kind: string;
  status: "running" | "completed" | "failed";
  created_at: number;
  finished_at: number | null;
  output_dir?: string | null;
  progress?: {
    stage?: string | null;
    message?: string | null;
    done?: number | null;
    total?: number | null;
  } | null;
  run_manifest?: string | null;
  result?: Record<string, any> | null;
  error?: string | null;
}

export function fetchFunCapabilities(): Promise<FunCapabilities> {
  return request<FunCapabilities>("/capabilities");
}

export function fetchFunJob(jobId: string): Promise<FunJob> {
  return request<FunJob>(`/jobs/${jobId}`);
}

export function planMoeify(body: Record<string, any>): Promise<FunJson> {
  return request<FunJson>("/moeify/plan", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function runMoeify(body: Record<string, any>): Promise<FunJob> {
  return request<FunJob>("/moeify/run", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function planArchitecture(body: Record<string, any>): Promise<FunJson> {
  return request<FunJson>("/architecture/plan", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function runArchitecture(body: Record<string, any>): Promise<FunJob> {
  return request<FunJob>("/architecture/run", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function planAbliterate(body: Record<string, any>): Promise<FunJson> {
  return request<FunJson>("/abliterate/plan", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function runAbliterate(body: Record<string, any>): Promise<FunJob> {
  return request<FunJob>("/abliterate/run", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function planDequantize(body: Record<string, any>): Promise<FunJson> {
  return request<FunJson>("/dequantize/plan", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function runDequantize(body: Record<string, any>): Promise<FunJob> {
  return request<FunJob>("/dequantize/run", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function planLoopify(body: Record<string, any>): Promise<FunJson> {
  return request<FunJson>("/loopify/plan", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function runLoopify(body: Record<string, any>): Promise<FunJob> {
  return request<FunJob>("/loopify/run", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function fetchLoopSupport(model: string): Promise<FunJson> {
  return request<FunJson>(`/loopify/support?model=${encodeURIComponent(model)}`);
}
