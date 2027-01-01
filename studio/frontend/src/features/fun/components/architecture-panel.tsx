// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { ModelField } from "./model-field";
import { Field, NumberInput, ResultBlock, SelectInput, TextInput, ToggleInput } from "./fun-ui";
import { planArchitectureApi, runArchitectureApi, useFunRun } from "../lib/use-fun-run";
import { type ReactElement, useState } from "react";

type GraphNode = {
  id: string;
  type: string;
  label: string;
  width?: number;
  norm: boolean;
  activation: string;
};

type GraphEdge = {
  id: string;
  source: string;
  target: string;
  kind: string;
};

const NODE_TYPES = ["input", "intermediate", "output", "block", "router", "adapter"];

function defaultNodes(): GraphNode[] {
  return [
    { id: "input", type: "input", label: "Input", width: 1024, norm: true, activation: "none" },
    { id: "intermediate", type: "intermediate", label: "Intermediate", width: 1024, norm: true, activation: "silu" },
    { id: "output", type: "output", label: "Output", width: 1024, norm: true, activation: "none" },
  ];
}

function defaultEdges(): GraphEdge[] {
  return [
    { id: "e1", source: "input", target: "intermediate", kind: "forward" },
    { id: "e2", source: "intermediate", target: "output", kind: "forward" },
  ];
}

function parseModes(text: string): Array<Record<string, any>> {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const [name, label, budget] = line.split(/[:\s]+/);
      return { name, label: label || name, budget: Number(budget) || 512 };
    });
}

export function ArchitecturePanel(): ReactElement {
  const [model, setModel] = useState("");
  const [maxContextWindow, setMaxContextWindow] = useState(131072);
  const [addReasoningModes, setAddReasoningModes] = useState("");
  const [changeReasoningModes, setChangeReasoningModes] = useState("");
  const [nodes, setNodes] = useState<GraphNode[]>(defaultNodes);
  const [edges, setEdges] = useState<GraphEdge[]>(defaultEdges);
  const run = useFunRun(planArchitectureApi, runArchitectureApi);

  const updateNode = (id: string, patch: Partial<GraphNode>) =>
    setNodes((current) => current.map((node) => (node.id === id ? { ...node, ...patch } : node)));
  const removeNode = (id: string) => {
    setNodes((current) => current.filter((node) => node.id !== id));
    setEdges((current) => current.filter((edge) => edge.source !== id && edge.target !== id));
  };
  const addNode = (type: string) => {
    const id = `node-${nodes.length + 1}`;
    setNodes((current) => [
      ...current,
      { id, type, label: type, norm: false, activation: "none" },
    ]);
  };

  const spec = {
    model,
    max_context_window: maxContextWindow,
    add_reasoning_modes: parseModes(addReasoningModes),
    change_reasoning_modes: parseModes(changeReasoningModes),
    architecture_graph: { nodes, edges },
  };

  return (
    <section className="elevated-card flex flex-col gap-4 p-5">
      <ModelField value={model} onChange={setModel} />
      <Field label="Max context window (up to 16000000)">
        <NumberInput value={maxContextWindow} onChange={setMaxContextWindow} min={1024} max={16000000} step={1024} />
      </Field>
      <Field label="Add Reasoning modes (name:label:budget)">
        <TextInput value={addReasoningModes} onChange={setAddReasoningModes} placeholder="fast:Fast:512" />
      </Field>
      <Field label="Change Reasoning modes (same format)">
        <TextInput value={changeReasoningModes} onChange={setChangeReasoningModes} placeholder="slow:Slow:1024" />
      </Field>

      <div className="rounded-xl border border-border/60 bg-muted/20 p-3">
        <h3 className="text-ui-12 font-semibold text-foreground">Architecture graph</h3>
        <p className="mt-1 max-w-3xl text-ui-10p5 leading-relaxed text-muted-foreground">
          Input, Intermediate and Output widths are editable; norms and activations toggle per node.
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          {NODE_TYPES.filter((type) => type !== "input" && type !== "intermediate" && type !== "output").map((type) => (
            <Button key={type} variant="outline" size="sm" onClick={() => addNode(type)}>
              Add {type}
            </Button>
          ))}
        </div>
        <ul className="mt-3 flex flex-col gap-2">
          {nodes.map((node) => (
            <li key={node.id} className="flex flex-wrap items-center gap-2 rounded-lg border border-border/60 p-2">
              <span className="w-32 text-ui-11 font-medium">{node.label}</span>
              <span className="w-24 text-ui-11 text-muted-foreground">{node.type}</span>
              <NumberInput value={node.width ?? 0} onChange={(value) => updateNode(node.id, { width: value })} min={1} />
              <ToggleInput checked={node.norm} onChange={(next) => updateNode(node.id, { norm: next })} label="norm" />
              <SelectInput
                value={node.activation}
                onChange={(value) => updateNode(node.id, { activation: value })}
                options={["none", "silu", "gelu", "swiglu"].map((option) => ({ value: option, label: option }))}
              />
              {!["input", "intermediate", "output"].includes(node.type) ? (
                <Button variant="ghost" size="sm" onClick={() => removeNode(node.id)}>Remove</Button>
              ) : null}
            </li>
          ))}
        </ul>

        <h3 className="mt-4 text-ui-12 font-semibold text-foreground">Edges</h3>
        <div className="mt-2 flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={() => setEdges((current) => [...current, { id: `e${current.length + 1}`, source: nodes[0]?.id ?? "input", target: nodes[1]?.id ?? "intermediate", kind: "forward" }])}>
            Add forward edge
          </Button>
          <Button variant="outline" size="sm" onClick={() => setEdges((current) => [...current, { id: `e${current.length + 1}`, source: nodes[0]?.id ?? "input", target: nodes[1]?.id ?? "intermediate", kind: "skip" }])}>
            Add skip link
          </Button>
          <Button variant="outline" size="sm" onClick={() => setEdges((current) => [...current, { id: `e${current.length + 1}`, source: nodes[0]?.id ?? "input", target: nodes[1]?.id ?? "intermediate", kind: "feedback" }])}>
            Add feedback loop
          </Button>
        </div>
        <ul className="mt-2 flex flex-col gap-2">
          {edges.map((edge) => (
            <li key={edge.id} className="flex flex-wrap items-center gap-2">
              <span className="w-24 text-ui-11 text-muted-foreground">{edge.id}</span>
              <select
                className="h-8 min-w-0 rounded-lg border border-border bg-background px-2 text-sm text-foreground outline-none focus-visible:ring-1 focus-visible:ring-ring"
                value={edge.source}
                onChange={(event) => setEdges((current) => current.map((item) => item.id === edge.id ? { ...item, source: event.target.value } : item))}
              >
                {nodes.map((node) => (
                  <option key={node.id} value={node.id}>{node.id}</option>
                ))}
              </select>
              <span>→</span>
              <select
                className="h-8 min-w-0 rounded-lg border border-border bg-background px-2 text-sm text-foreground outline-none focus-visible:ring-1 focus-visible:ring-ring"
                value={edge.target}
                onChange={(event) => setEdges((current) => current.map((item) => item.id === edge.id ? { ...item, target: event.target.value } : item))}
              >
                {nodes.map((node) => (
                  <option key={node.id} value={node.id}>{node.id}</option>
                ))}
              </select>
              <select
                className="h-8 min-w-0 rounded-lg border border-border bg-background px-2 text-sm text-foreground outline-none focus-visible:ring-1 focus-visible:ring-ring"
                value={edge.kind}
                onChange={(event) => setEdges((current) => current.map((item) => item.id === edge.id ? { ...item, kind: event.target.value } : item))}
              >
                <option value="forward">forward</option>
                <option value="skip">skip</option>
                <option value="feedback">feedback</option>
              </select>
              <Button variant="ghost" size="sm" onClick={() => setEdges((current) => current.filter((item) => item.id !== edge.id))}>Delete</Button>
            </li>
          ))}
        </ul>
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
