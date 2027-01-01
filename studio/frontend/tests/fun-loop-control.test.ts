// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const composer = readFileSync(new URL("../src/features/chat/shared-composer.tsx", import.meta.url), "utf8");
const architecture = readFileSync(new URL("../src/features/fun/components/architecture-panel.tsx", import.meta.url), "utf8");

test("composer exposes Example Loop and the Loop Amount options", () => {
  assert.match(composer, /Example Loop/);
  assert.match(composer, /Loop Amount 1x \(Doesn't loop\), 2x, 3x, 4x,/);
});

test("the architecture feedback loop uses distinct source and target nodes", () => {
  assert.ok(
    architecture.includes(
      'target: nodes[1]?.id ?? "intermediate", kind: "feedback"',
    ),
  );
});
