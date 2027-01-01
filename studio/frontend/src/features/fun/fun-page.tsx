// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PillTabs } from "@/features/model-picker";
import { ScalerPanel } from "@/features/advanced/components/scaler-panel";
import { MergePage } from "@/features/advanced/merge-page";
import { ArchitecturePanel } from "./components/architecture-panel";
import { AbliteratePanel } from "./components/abliterate-panel";
import { DequantizePanel } from "./components/dequantize-panel";
import { LoopifyPanel } from "./components/loopify-panel";
import { MoeifyPanel } from "./components/moeify-panel";
import { type ReactElement, useState } from "react";

const TABS = [
  { value: "scaler", label: "Scaler" },
  { value: "merge", label: "Merge" },
  { value: "moeify", label: "Moeify" },
  { value: "architecture", label: "Modify Architecture" },
  { value: "abliterate", label: "Abliterate" },
  { value: "dequantize", label: "Dequantize" },
  { value: "loopify", label: "Loopify" },
] as const;

export function FunPage(): ReactElement {
  const [tab, setTab] = useState<string>("scaler");
  return (
    <div className="flex h-full min-h-0 flex-col bg-background">
      <div className="mx-auto flex w-full max-w-[calc(1180px*var(--ui-space-scale,1))] flex-col gap-6 px-5 pb-20 pt-8 max-sm:px-4 sm:px-9">
        <header className="font-heading flex flex-col gap-2">
          <h1 className="page-title-halo text-ui-30 font-semibold leading-[1.04] tracking-[-0.028em] text-foreground sm:text-ui-34">
            Fun
          </h1>
          <p className="page-title-halo text-sm text-muted-foreground">
            One surface for scaling, merging, and the checkpoint transforms.
          </p>
        </header>
        <PillTabs
          tabs={TABS.map((tab) => ({ value: tab.value, label: tab.label }))}
          value={tab}
          onValueChange={setTab}
          ariaLabel="Fun tools"
        />
        <section className="elevated-card flex flex-col gap-4 p-5">
          {tab === "scaler" ? <ScalerPanel /> : null}
          {tab === "merge" ? <MergePage embedded /> : null}
          {tab === "moeify" ? <MoeifyPanel /> : null}
          {tab === "architecture" ? <ArchitecturePanel /> : null}
          {tab === "abliterate" ? <AbliteratePanel /> : null}
          {tab === "dequantize" ? <DequantizePanel /> : null}
          {tab === "loopify" ? <LoopifyPanel /> : null}
        </section>
      </div>
    </div>
  );
}
