// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { ModelField } from "./model-field";
import { Field, NumberInput, ResultBlock, SelectInput, TextInput } from "./fun-ui";
import { planAbliterateApi, runAbliterateApi, useFunRun } from "../lib/use-fun-run";
import { type ReactElement, useState } from "react";

export function AbliteratePanel(): ReactElement {
  const [model, setModel] = useState("");
  const [method, setMethod] = useState("orthogonalize");
  const [strength, setStrength] = useState(1);
  const [layerMode, setLayerMode] = useState<"all" | "range">("all");
  const [layerStart, setLayerStart] = useState(0);
  const [layerEnd, setLayerEnd] = useState(0);
  const [direction, setDirection] = useState("");
  const run = useFunRun(planAbliterateApi, runAbliterateApi);
  const spec = {
    model,
    method,
    strength,
    ...(layerMode === "all"
      ? { layers: "all" }
      : { layer_start: layerStart, layer_end: layerEnd }),
    direction: direction ? direction.split(",").map(Number) : undefined,
  };

  return (
    <section className="elevated-card flex flex-col gap-4 p-5">
      <ModelField value={model} onChange={setModel} />
      <div className="grid gap-3 @2xl/train-card:grid-cols-3">
        <Field label="Method">
          <SelectInput
            value={method}
            onChange={setMethod}
            options={[
              { value: "orthogonalize", label: "orthogonalize" },
              { value: "norm_preserve", label: "norm_preserve" },
            ]}
          />
        </Field>
        <Field label="Strength (0–2)">
          <NumberInput value={strength} onChange={setStrength} min={0} max={2} step={0.1} />
        </Field>
        <Field label="Layers">
          <SelectInput
            value={layerMode}
            onChange={(value) => setLayerMode(value as "all" | "range")}
            options={[
              { value: "all", label: "all" },
              { value: "range", label: "layer range" },
            ]}
          />
        </Field>
        {layerMode === "range" ? (
          <>
            <Field label="Layer start">
              <NumberInput value={layerStart} onChange={setLayerStart} min={0} max={1024} step={1} />
            </Field>
            <Field label="Layer end">
              <NumberInput value={layerEnd} onChange={setLayerEnd} min={layerStart} max={1024} step={1} />
            </Field>
          </>
        ) : null}
      </div>
      <Field label="Direction (comma-separated floats; required unless prompts are supported)">
        <TextInput value={direction} onChange={setDirection} placeholder="0.1,-0.2,0.3" />
      </Field>
      <div className="flex flex-wrap gap-2">
        <Button variant="outline" size="sm" onClick={() => run.makePlan({ ...spec, model })} disabled={!model || run.planning}>
          Plan
        </Button>
        <Button variant="outline" size="sm" onClick={() => run.startRun({ ...spec, model })} disabled={!model || !run.plan || !run.plan.runnable || run.running}>
          Run
        </Button>
        <Button variant="ghost" size="sm" onClick={run.clear}>Clear</Button>
      </div>
      {run.planError ? <p className="text-ui-11 text-destructive">{run.planError}</p> : null}
      {run.plan ? <ResultBlock result={run.plan} /> : null}
      {run.runError ? <p className="text-ui-11 text-destructive">{run.runError}</p> : null}
      {run.result ? <ResultBlock result={run.result} /> : null}
    </section>
  );
}
