// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The dark shell is flat: the sidebar sits flush to the window edge, one tone over the black page,
// split off by a single hairline, and the content fills the rest with no inset.
//
// It used to be two floating glass panels with a 12px inset. That geometry fought shadcn's
// `size-full` utility (the sidebar hung 12px past the window bottom until `!important` was added),
// and the blur, radius and tinted backdrop were removed for a minimal look. These assertions keep
// the inset from creeping back in half-applied: a margin on either side without the other is what
// made the shell look crooked before.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const CSS = readSrc("index.css");

function rule(selector: string): string {
  const start = CSS.indexOf(`${selector} {`);
  assert.ok(start > 0, `the ${selector} rule moved: re-anchor this test rather than deleting it`);
  return CSS.slice(start, CSS.indexOf("}", start));
}

test("the dark sidebar is flush and separated by a hairline, not a floating panel", () => {
  const sidebar = rule('.dark [data-sidebar="sidebar"]');

  assert.doesNotMatch(sidebar, /margin:/, "an inset margin reintroduces the floating panel");
  assert.doesNotMatch(sidebar, /backdrop-filter:/);
  assert.doesNotMatch(sidebar, /border/, "no radius, and no second edge line on the inner panel");
  assert.match(
    rule('.dark [data-slot="sidebar-container"][data-side="left"]'),
    /border-right:\s*1px solid var\(--sidebar-border\)/,
  );
});

test("the dark content area fills the window with no inset", () => {
  const content = rule('.dark [data-slot="sidebar-inset"]');

  assert.doesNotMatch(content, /margin:/, "the content and sidebar must agree: neither is inset");
  assert.doesNotMatch(content, /border-radius:/);
  assert.match(content, /background:\s*var\(--background\)/);
});
