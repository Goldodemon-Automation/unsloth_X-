// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { hfApiToken, useHfTokenStore } from "@/features/hub";
import { useEffect, useState } from "react";
import { planScaler } from "../api/advanced-api";
import { type ScalerSupport, scalerSupportFromPlan } from "./scaler-support";

// One answer per model per session: switching back to a model already checked is instant,
// and the card does not flicker in and out while the same plan is fetched again.
const answers = new Map<string, Exclude<ScalerSupport, "checking">>();

/** Whether `model` can be scaled; `checking` until the plan answers. */
export function useScalerSupport(model: string | null): ScalerSupport {
  const accessToken = hfApiToken(useHfTokenStore((state) => state.token));
  const source = model?.trim() ?? "";
  // A token can turn a gated 401 into a readable config, so it is part of the question.
  const key = `${source}\n${accessToken ? "token" : ""}`;
  const [support, setSupport] = useState<ScalerSupport>(
    () => answers.get(key) ?? "checking",
  );

  useEffect(() => {
    if (!source) return;
    const known = answers.get(key);
    if (known) {
      setSupport(known);
      return;
    }
    setSupport("checking");
    let cancelled = false;
    planScaler({ source, direction: "grow", method: "depth", hf_token: accessToken })
      .then((plan) => {
        // Only a real plan is remembered; a failed request (offline, a 401 before the token
        // is set) is answered for now and asked again the next time this model is selected.
        const answer = scalerSupportFromPlan(plan);
        answers.set(key, answer);
        if (!cancelled) setSupport(answer);
      })
      .catch(() => {
        if (!cancelled) setSupport(scalerSupportFromPlan(null));
      });
    return () => {
      cancelled = true;
    };
  }, [key, source, accessToken]);

  return source ? support : "checking";
}
