// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { ModelField } from "./model-field";
import { Field, NumberInput, ResultBlock, SelectInput } from "./fun-ui";
import {
  planMoeifyApi,
  runMoeifyApi,
  useFunRun,
} from "../lib/use-fun-run";
import { type ReactElement, useState } from "react";

export function MoeifyPanel(): ReactElement {
  const [model, setModel] = useState("");
  const [expertsAmount, setExpertsAmount] = useState(4);
  const [expertsPerBlock, setExpertsPerBlock] = useState(4);
  const [topK, setTopK] = useState(1);
  const [activationBudgetPct, setActivationBudgetPct] = useState(50);
  const [gatingTemperature, setGatingTemperature] = useState(1);
  const [loadBalancingBias, setLoadBalancingBias] = useState(0);
  const [topKRouting, setTopKRouting] = useState("top_k");
  const run = useFunRun(planMoeifyApi, runMoeifyApi);
  const spec = {
    model,
    experts_amount: expertsAmount,
    experts_per_block: expertsPerBlock,
    top_k: topK,
    activation_budget_pct: activationBudgetPct,
    gating_temperature: gatingTemperature,
    load_balancing_bias: loadBalancingBias,
    top_k_routing: topKRouting,
  };

  return (
    <section className="elevated-card flex flex-col gap-4 p-5">
      <ModelField value={model} onChange={setModel} />
      <div className="grid gap-3 @2xl/train-card:grid-cols-4">
        <Field label="Experts amount">
          <NumberInput value={expertsAmount} onChange={setExpertsAmount} min={2} max={64} />
        </Field>
        <Field label="Experts per block">
          <NumberInput value={expertsPerBlock} onChange={setExpertsPerBlock} min={2} max={64} />
        </Field>
        <Field label="Experts activated (top-k)">
          <NumberInput value={topK} onChange={setTopK} min={1} max={64} />
        </Field>
        <Field label="Activation budget (%)">
          <NumberInput value={activationBudgetPct} onChange={setActivationBudgetPct} min={1} max={100} step={1} />
        </Field>
      </div>
      <div className="grid gap-3 @2xl/train-card:grid-cols-3">
        <Field label="Gating temperature">
          <NumberInput value={gatingTemperature} onChange={setGatingTemperature} min={0.001} max={10} step={0.01} />
        </Field>
        <Field label="Load-balancing bias">
          <NumberInput value={loadBalancingBias} onChange={setLoadBalancingBias} min={-10} max={10} step={0.01} />
        </Field>
        <Field label="Top-k routing">
          <SelectInput
            value={topKRouting}
            onChange={setTopKRouting}
            options={[
              { value: "top_k", label: "top_k" },
              { value: "soft_top_k", label: "soft_top_k" },
              { value: "expert_choice", label: "expert_choice" },
            ]}
          />
        </Field>
      </div>
      <div className="flex flex-wrap gap-2">
        <Button
          variant="outline"
          size="sm"
          onClick={() => run.makePlan({ ...spec, model })}
          disabled={!model || run.planning}
        >
          Plan
        </Button>
        <Button
          variant="outline"
          size="sm"
          onClick={() => run.startRun({ ...spec, model })}
          disabled={!model || !run.plan || !run.plan.runnable || run.running}
        >
          Run
        </Button>
        <Button variant="ghost" size="sm" onClick={run.clear}>
          Clear
        </Button>
      </div>
      {run.planError ? <p className="text-ui-11 text-destructive">{run.planError}</p> : null}
      {run.plan ? <ResultBlock result={run.plan} /> : null}
      {run.runError ? <p className="text-ui-11 text-destructive">{run.runError}</p> : null}
      {run.job ? (
        <p className="text-ui-11 text-muted-foreground">
          Job {run.job.job_id}: {run.job.status}
        </p>
      ) : null}
      {run.result ? <ResultBlock result={run.result} /> : null}
    </section>
  );
}
