// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { ModelField } from "./model-field";
import { Field, NumberInput, ResultBlock, SelectInput, ToggleInput } from "./fun-ui";
import { planLoopifyApi, runLoopifyApi, useFunRun } from "../lib/use-fun-run";
import { type ReactElement, useState } from "react";

export function LoopifyPanel(): ReactElement {
  const [model, setModel] = useState("");
  const [loops, setLoops] = useState(1);
  const [loopAmount, setLoopAmount] = useState(1);
  const [preludeLayers, setPreludeLayers] = useState(0);
  const [codaLayers, setCodaLayers] = useState(0);
  const [sharedCore, setSharedCore] = useState(true);
  const [mode, setMode] = useState("shared_core");
  const [exitGate, setExitGate] = useState(false);
  const [crossTokenStateCarry, setCrossTokenStateCarry] = useState(false);
  const run = useFunRun(planLoopifyApi, runLoopifyApi);
  const spec = {
    model,
    loops,
    loop_amount: loopAmount,
    prelude_layers: preludeLayers,
    coda_layers: codaLayers,
    shared_core: sharedCore,
    mode,
    exit_gate: exitGate,
    cross_token_state_carry: crossTokenStateCarry,
  };

  return (
    <section className="elevated-card flex flex-col gap-4 p-5">
      <h3 className="text-ui-12 font-semibold text-foreground">Example Loop</h3>
      <p className="text-ui-10p5 text-muted-foreground">Loop Amount 1x (Doesn't loop), 2x, 3x, 4x,</p>
      <ModelField value={model} onChange={setModel} />
      <div className="grid gap-3 @2xl/train-card:grid-cols-4">
        <Field label="Loops">
          <NumberInput value={loops} onChange={setLoops} min={1} max={16} />
        </Field>
        <Field label="Loop amount">
          <NumberInput value={loopAmount} onChange={setLoopAmount} min={1} max={4} />
        </Field>
        <Field label="Prelude layers">
          <NumberInput value={preludeLayers} onChange={setPreludeLayers} min={0} />
        </Field>
        <Field label="Coda layers">
          <NumberInput value={codaLayers} onChange={setCodaLayers} min={0} />
        </Field>
      </div>
      <div className="grid gap-3 @2xl/train-card:grid-cols-3">
        <Field label="Mode">
          <SelectInput
            value={mode}
            onChange={setMode}
            options={[
              { value: "shared_core", label: "shared_core" },
              { value: "block_stack", label: "block_stack" },
            ]}
          />
        </Field>
        <ToggleInput checked={exitGate} onChange={setExitGate} label="Exit gate" />
        <ToggleInput checked={crossTokenStateCarry} onChange={setCrossTokenStateCarry} label="Cross-token state carry" />
      </div>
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
