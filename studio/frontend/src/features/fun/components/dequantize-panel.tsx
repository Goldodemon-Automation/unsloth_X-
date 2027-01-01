// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { ModelField } from "./model-field";
import { Field, ResultBlock, SelectInput } from "./fun-ui";
import { planDequantizeApi, runDequantizeApi, useFunRun } from "../lib/use-fun-run";
import { type ReactElement, useState } from "react";

export function DequantizePanel(): ReactElement {
  const [model, setModel] = useState("");
  const [targetDtype, setTargetDtype] = useState("bf16");
  const run = useFunRun(planDequantizeApi, runDequantizeApi);
  const spec = { model, target_dtype: targetDtype };

  return (
    <section className="elevated-card flex flex-col gap-4 p-5">
      <ModelField value={model} onChange={setModel} />
      <Field label="Target dtype">
        <SelectInput
          value={targetDtype}
          onChange={setTargetDtype}
          options={[
            { value: "bf16", label: "bf16" },
            { value: "fp16", label: "fp16" },
            { value: "fp32", label: "fp32" },
          ]}
        />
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
