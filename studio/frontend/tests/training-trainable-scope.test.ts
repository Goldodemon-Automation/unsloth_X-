// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

import type {
  TrainableScope,
  TrainingConfigState,
} from "../src/features/training/types/config.ts";
import type { TrainingMethod } from "../src/types/training.ts";

registerBundlerResolver();
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);
const { initialTrainingConfigState } = await import(
  "../src/features/training/stores/training-config-policy.ts"
);
const { partializeTrainingConfig } = await import(
  "../src/features/training/stores/training-config-persistence.ts"
);
const { runConfigDraftSelections } = await import(
  "../src/features/training/lib/run-config-draft.ts"
);
const {
  formatParamCount,
  parseLayerIndex,
  parseParamCount,
  parseTrainableScope,
  trainableScopeIssues,
  trainableScopePayload,
} = await import("../src/features/training/lib/trainable-scope.ts");

const SCOPE: TrainableScope = {
  layerStart: 4,
  layerEnd: 31,
  minParameters: 100,
  maxParameters: 7_000_000_000,
};

function config(patch: Partial<TrainingConfigState> = {}): TrainingConfigState {
  return {
    ...initialTrainingConfigState,
    selectedModel: "unsloth/Llama-3.2-1B",
    modelType: "text",
    datasetSource: "huggingface",
    dataset: "unsloth/alpaca-cleaned",
    datasetSplit: "train",
    datasetFormat: "auto",
    trainingMethod: "lora",
    ...patch,
  };
}

test("counts read the units a model card uses, with K, M and B", () => {
  assert.deepEqual(parseParamCount("0.1K"), { ok: true, value: 100 });
  assert.deepEqual(parseParamCount("500m"), { ok: true, value: 500_000_000 });
  assert.deepEqual(parseParamCount(" 7B "), { ok: true, value: 7_000_000_000 });
  assert.deepEqual(parseParamCount("1.5B"), { ok: true, value: 1_500_000_000 });
  assert.deepEqual(parseParamCount("4096"), { ok: true, value: 4096 });
});

test("an empty count is open, and zero or malformed text is refused", () => {
  assert.deepEqual(parseParamCount(""), { ok: true, value: null });
  assert.deepEqual(parseParamCount("   "), { ok: true, value: null });
  assert.equal(parseParamCount("0").ok, false);
  assert.equal(parseParamCount("0K").ok, false);
  assert.equal(parseParamCount("lots").ok, false);
  assert.equal(parseParamCount("1.2.3B").ok, false);
});

test("a count formats as a readable label; counts under a thousand stay plain", () => {
  assert.equal(formatParamCount(100), "100");
  assert.equal(formatParamCount(7_000_000_000), "7B");
  assert.equal(formatParamCount(1_500_000_000), "1.5B");
  assert.equal(formatParamCount(1_000_000), "1M");
  assert.equal(formatParamCount(512), "512");
});

test("layer indices are whole, 0-based numbers", () => {
  assert.deepEqual(parseLayerIndex(""), { ok: true, value: null });
  assert.deepEqual(parseLayerIndex("0"), { ok: true, value: 0 });
  assert.deepEqual(parseLayerIndex("31"), { ok: true, value: 31 });
  assert.equal(parseLayerIndex("-1").ok, false);
  assert.equal(parseLayerIndex("2.5").ok, false);
});

test("a range whose ends are reversed is flagged, a valid one is not", () => {
  assert.deepEqual(trainableScopeIssues(SCOPE), []);
  assert.deepEqual(
    trainableScopeIssues({ ...SCOPE, layerStart: 9, layerEnd: 3 }),
    ["layerOrder"],
  );
  assert.deepEqual(
    trainableScopeIssues({ ...SCOPE, minParameters: 10, maxParameters: 5 }),
    ["sizeOrder"],
  );
});

test("no bound means no scope: the request carries null and the method trains its default set", () => {
  assert.equal(trainableScopePayload(null), null);
  assert.equal(
    trainableScopePayload({
      layerStart: null,
      layerEnd: null,
      minParameters: null,
      maxParameters: null,
    }),
    null,
  );
  assert.deepEqual(trainableScopePayload(SCOPE), {
    layer_start: 4,
    layer_end: 31,
    min_parameters: 100,
    max_parameters: 7_000_000_000,
  });
});

test("every training method posts the chosen scope", () => {
  const methods: TrainingMethod[] = [
    "cora",
    "qlora",
    "lora",
    "full",
    "cpt",
    "rl",
  ];
  for (const trainingMethod of methods) {
    const payload = buildTrainingStartPayload(
      config({ trainingMethod, trainableScope: SCOPE }),
      null,
    );
    assert.deepEqual(
      payload.trainable_scope,
      {
        layer_start: 4,
        layer_end: 31,
        min_parameters: 100,
        max_parameters: 7_000_000_000,
      },
      trainingMethod,
    );
  }
});

test("an unset scope keeps the payload's null shape", () => {
  const payload = buildTrainingStartPayload(config(), null);
  assert.equal(payload.trainable_scope, null);
});

test("a saved run restores its scope; malformed values are dropped", () => {
  assert.deepEqual(
    parseTrainableScope({
      layer_start: 4,
      layer_end: null,
      min_parameters: 100,
      max_parameters: null,
    }),
    { layerStart: 4, layerEnd: null, minParameters: 100, maxParameters: null },
  );
  assert.equal(parseTrainableScope(null), null);
  assert.equal(parseTrainableScope("layers 4-31"), null);
  assert.equal(parseTrainableScope({ layer_start: -1 }), null);
  assert.equal(parseTrainableScope({ layer_start: 2.5 }), null);
  assert.equal(parseTrainableScope({}), null);
});

test("the scope persists with the rest of the config", () => {
  const persisted = partializeTrainingConfig(
    config({ trainableScope: SCOPE }) as never,
  );
  assert.deepEqual(persisted.trainableScope, SCOPE);
});

test("reopening a saved run shows the scope it trained with", () => {
  const draft = runConfigDraftSelections({
    model_name: "unsloth/Llama-3.2-1B",
    trainable_scope: {
      layer_start: 4,
      layer_end: 31,
      min_parameters: 100,
      max_parameters: 7_000_000_000,
    },
  } as never);
  assert.deepEqual(draft.trainableScope, SCOPE);
});
