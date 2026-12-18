// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The Train page drops its Model scaling card for a model the Scaler cannot work on. "Cannot"
// is the checkpoint's own refusal (the plan's `blocked`), not a refusal about the request or
// the host, and a plan that could not be produced at all counts as cannot.

import assert from "node:assert/strict";
import test from "node:test";

import { scalerSupportFromPlan } from "../src/features/advanced/lib/scaler-support.ts";
import { readSrc } from "./helpers/kit.ts";

test("a plan the checkpoint itself blocks is unsupported", () => {
  assert.equal(scalerSupportFromPlan({ blocked: true }), "unsupported");
});

test("an unblocked plan is supported, even when this run is not ready", () => {
  // `runnable: false` (engine missing here, nothing to grow) must not hide the card.
  assert.equal(
    scalerSupportFromPlan({ blocked: false, runnable: false } as { blocked: boolean }),
    "supported",
  );
});

test("no plan at all is unsupported", () => {
  assert.equal(scalerSupportFromPlan(null), "unsupported");
});

test("the Train page renders the scaling card only behind the support check", () => {
  const wizard = readSrc("features/studio/wizard/training-wizard.tsx");
  const gate = wizard.indexOf("{showScaling ? (");
  const card = wizard.indexOf('title="Model scaling"');
  assert.ok(gate > 0, "the scaling card lost its support gate");
  assert.ok(card > gate, "the scaling card must sit inside the showScaling branch");
  assert.match(
    wizard,
    /const showScaling = !selectedModel \|\| scalerSupport === "supported";/,
  );
});
