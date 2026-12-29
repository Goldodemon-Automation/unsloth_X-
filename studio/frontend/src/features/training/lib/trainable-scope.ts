// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainableScopePayload } from "../types/api";
import type { TrainableScope } from "../types/config";

/** The form's starting point when a bound is first edited from "train everything". */
export const EMPTY_TRAINABLE_SCOPE: TrainableScope = {
  layerStart: null,
  layerEnd: null,
  minParameters: null,
  maxParameters: null,
};

// Element counts use decimal units, as the Hub writes parameter counts (7B = 7e9).
const COUNT_UNITS: readonly (readonly [number, string])[] = [
  [1e12, "T"],
  [1e9, "B"],
  [1e6, "M"],
  [1e3, "K"],
];
const UNIT_SCALE: Record<string, number> = {
  "": 1,
  k: 1e3,
  m: 1e6,
  b: 1e9,
  t: 1e12,
};
const COUNT_PATTERN = /^(\d+(?:\.\d+)?)\s*([kmbt]?)$/i;
const LAYER_PATTERN = /^\d+$/;

export type ParsedBound = { ok: true; value: number | null } | { ok: false };

/** "" is an open bound (null). "0.1K" -> 100, "7B" -> 7e9. Zero and malformed text are refused. */
export function parseParamCount(text: string): ParsedBound {
  const trimmed = text.trim();
  if (trimmed === "") {
    return { ok: true, value: null };
  }
  const match = COUNT_PATTERN.exec(trimmed);
  if (!match) {
    return { ok: false };
  }
  const value = Math.round(
    Number(match[1]) * UNIT_SCALE[match[2].toLowerCase()],
  );
  return value > 0 ? { ok: true, value } : { ok: false };
}

/** "" is an open bound (null). A layer is a 0-based index written as a whole number. */
export function parseLayerIndex(text: string): ParsedBound {
  const trimmed = text.trim();
  if (trimmed === "") {
    return { ok: true, value: null };
  }
  if (!LAYER_PATTERN.test(trimmed)) {
    return { ok: false };
  }
  return { ok: true, value: Number(trimmed) };
}

/** 7e9 -> "7B", 1.5e9 -> "1.5B". Counts under a thousand stay plain: 100 -> "100". */
export function formatParamCount(count: number): string {
  for (const [scale, unit] of COUNT_UNITS) {
    if (count >= scale) {
      return `${Number((count / scale).toFixed(2))}${unit}`;
    }
  }
  return String(count);
}

export function hasTrainableScopeBounds(
  scope: TrainableScope | null,
): scope is TrainableScope {
  return (
    scope !== null &&
    (scope.layerStart !== null ||
      scope.layerEnd !== null ||
      scope.minParameters !== null ||
      scope.maxParameters !== null)
  );
}

export type TrainableScopeIssue = "layerOrder" | "sizeOrder";

/** Ranges that cannot select anything. The backend refuses the same pairs, so the form says so first. */
export function trainableScopeIssues(
  scope: TrainableScope,
): TrainableScopeIssue[] {
  const issues: TrainableScopeIssue[] = [];
  if (
    scope.layerStart !== null &&
    scope.layerEnd !== null &&
    scope.layerEnd < scope.layerStart
  ) {
    issues.push("layerOrder");
  }
  if (
    scope.minParameters !== null &&
    scope.maxParameters !== null &&
    scope.maxParameters < scope.minParameters
  ) {
    issues.push("sizeOrder");
  }
  return issues;
}

/** The request field: null when no bound is set, so the method trains its default set. */
export function trainableScopePayload(
  scope: TrainableScope | null,
): TrainableScopePayload | null {
  if (!hasTrainableScopeBounds(scope)) {
    return null;
  }
  return {
    layer_start: scope.layerStart,
    layer_end: scope.layerEnd,
    min_parameters: scope.minParameters,
    max_parameters: scope.maxParameters,
  };
}

/** Reads a saved run's trainable_scope back into the form; anything malformed is dropped. */
export function parseTrainableScope(value: unknown): TrainableScope | null {
  if (typeof value !== "object" || value === null) {
    return null;
  }
  const record = value as Record<string, unknown>;
  const bound = (key: string): number | null => {
    const candidate = record[key];
    return typeof candidate === "number" &&
      Number.isInteger(candidate) &&
      candidate >= 0
      ? candidate
      : null;
  };
  const scope: TrainableScope = {
    layerStart: bound("layer_start"),
    layerEnd: bound("layer_end"),
    minParameters: bound("min_parameters"),
    maxParameters: bound("max_parameters"),
  };
  return hasTrainableScopeBounds(scope) ? scope : null;
}
