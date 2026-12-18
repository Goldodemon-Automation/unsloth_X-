// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * Whether a model can be scaled at all, as opposed to whether one particular run is ready.
 *
 * A grow plan's `blocked` is set only by the checkpoint itself (quantized, an adapter,
 * Mixture-of-Experts, an unsupported family, or a config with no readable size). Refusals
 * about the request or the host (no growth, engine not loadable here) are added after it and
 * leave `blocked` false, so they do not make a model "unsupported". A plan that could not be
 * produced at all (no readable config.json) means the Scaler cannot work on the model either.
 */
export type ScalerSupport = "checking" | "supported" | "unsupported";

export function scalerSupportFromPlan(
  plan: { blocked: boolean } | null,
): Exclude<ScalerSupport, "checking"> {
  return plan && !plan.blocked ? "supported" : "unsupported";
}
