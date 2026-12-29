// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { usePlatformStore } from "@/config/env";
import { useExportSizeEstimate } from "@/features/export/hooks/use-export-size-estimate";
import { getHfToken } from "@/features/hub/stores/hf-token-store";
import { useTrainingConfigStore } from "@/features/training";
import {
  EMPTY_TRAINABLE_SCOPE,
  formatParamCount,
  hasTrainableScopeBounds,
  parseLayerIndex,
  parseParamCount,
  trainableScopeIssues,
} from "@/features/training/lib/trainable-scope";
import type { TrainableScope } from "@/features/training/types/config";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { ParamsRow } from "./params-section-controls";

type Translate = ReturnType<typeof useT>;

function describeLayers(
  t: Translate,
  { layerStart, layerEnd }: TrainableScope,
): string {
  if (layerEnd === null) {
    return layerStart === null
      ? t("studio.params.trainableScope.layersAll")
      : t("studio.params.trainableScope.layersFromOn", { from: layerStart });
  }
  return layerStart === null
    ? t("studio.params.trainableScope.layersUpTo", { to: layerEnd })
    : t("studio.params.trainableScope.layersBetween", {
        from: layerStart,
        to: layerEnd,
      });
}

function describeTensors(
  t: Translate,
  { minParameters, maxParameters }: TrainableScope,
): string {
  if (maxParameters === null) {
    return minParameters === null
      ? t("studio.params.trainableScope.tensorsAll")
      : t("studio.params.trainableScope.tensorsAtLeast", {
          min: formatParamCount(minParameters),
        });
  }
  return minParameters === null
    ? t("studio.params.trainableScope.tensorsAtMost", {
        max: formatParamCount(maxParameters),
      })
    : t("studio.params.trainableScope.tensorsBetween", {
        min: formatParamCount(minParameters),
        max: formatParamCount(maxParameters),
      });
}

const formatBound = (value: number | null): string =>
  value === null ? "" : formatParamCount(value);

/** A parameter-count field that keeps what the user typed (e.g. "0.1K") until it is a valid count. */
function ParamCountField({
  label,
  value,
  placeholder,
  disabled,
  onCommit,
}: {
  label: string;
  value: number | null;
  placeholder: string;
  disabled: boolean;
  onCommit: (value: number | null) => void;
}): ReactElement {
  const [text, setText] = useState(() => formatBound(value));
  // Follow the stored value when it changes from outside (a reset, a saved run), but not
  // while the typed text already means that value, so "1.50" does not snap to "1.5".
  useEffect(() => {
    setText((current) => {
      const parsed = parseParamCount(current);
      return parsed.ok && parsed.value === value ? current : formatBound(value);
    });
  }, [value]);

  return (
    <Input
      aria-label={label}
      aria-invalid={!parseParamCount(text).ok}
      value={text}
      placeholder={placeholder}
      disabled={disabled}
      autoComplete="off"
      spellCheck={false}
      onChange={(event) => {
        setText(event.target.value);
        const parsed = parseParamCount(event.target.value);
        if (parsed.ok) {
          onCommit(parsed.value);
        }
      }}
    />
  );
}

export function TrainableScopeSection(): ReactElement {
  const t = useT();
  const deviceType = usePlatformStore((state) => state.deviceType);
  const store = useTrainingConfigStore(
    useShallow((state) => ({
      selectedModel: state.selectedModel,
      trainableScope: state.trainableScope,
      setTrainableScope: state.setTrainableScope,
    })),
  );
  // Only mounted in advanced mode, so start expanded when the user switches to it.
  const [open, setOpen] = useState(true);
  const modelSize = useExportSizeEstimate(store.selectedModel, getHfToken())
    .data?.total_params;

  const scope = store.trainableScope ?? EMPTY_TRAINABLE_SCOPE;
  const issues = trainableScopeIssues(scope);
  // The MLX trainer cannot freeze tensors by name yet; the backend refuses the run too.
  const disabled = deviceType === "mac";

  const commit = (next: TrainableScope) =>
    store.setTrainableScope(hasTrainableScopeBounds(next) ? next : null);
  const setLayer = (key: "layerStart" | "layerEnd", text: string) => {
    const parsed = parseLayerIndex(text);
    if (parsed.ok) {
      commit({ ...scope, [key]: parsed.value });
    }
  };

  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          className={`size-3.5 transition-transform ${open ? "rotate-180" : ""}`}
        />
        {t("studio.params.trainableScope.title")}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-3 data-[state=open]:overflow-visible">
        <div className="pt-1.5 flex flex-col gap-4">
          <p className="text-ui-10p5 leading-ui-14 text-muted-foreground/70">
            {disabled
              ? t("studio.params.trainableScope.mlxUnsupported")
              : t("studio.params.trainableScope.hint")}
          </p>

          <ParamsRow label={t("studio.params.trainableScope.layers")}>
            <div className="flex items-center gap-2">
              <Input
                type="number"
                inputMode="numeric"
                min={0}
                step={1}
                aria-label={t("studio.params.trainableScope.layersFrom")}
                placeholder="0"
                value={scope.layerStart ?? ""}
                disabled={disabled}
                onChange={(event) => setLayer("layerStart", event.target.value)}
              />
              <span className="text-ui-10p5 text-muted-foreground">
                {t("studio.params.trainableScope.to")}
              </span>
              <Input
                type="number"
                inputMode="numeric"
                min={0}
                step={1}
                aria-label={t("studio.params.trainableScope.layersTo")}
                placeholder={t("studio.params.trainableScope.last")}
                value={scope.layerEnd ?? ""}
                disabled={disabled}
                onChange={(event) => setLayer("layerEnd", event.target.value)}
              />
            </div>
          </ParamsRow>

          <ParamsRow label={t("studio.params.trainableScope.tensors")}>
            <div className="flex items-center gap-2">
              <ParamCountField
                label={t("studio.params.trainableScope.tensorsMin")}
                value={scope.minParameters}
                placeholder="0.1K"
                disabled={disabled}
                onCommit={(minParameters) =>
                  commit({ ...scope, minParameters })
                }
              />
              <span className="text-ui-10p5 text-muted-foreground">
                {t("studio.params.trainableScope.to")}
              </span>
              <ParamCountField
                label={t("studio.params.trainableScope.tensorsMax")}
                value={scope.maxParameters}
                placeholder={
                  modelSize
                    ? formatParamCount(modelSize)
                    : t("studio.params.trainableScope.noLimit")
                }
                disabled={disabled}
                onCommit={(maxParameters) =>
                  commit({ ...scope, maxParameters })
                }
              />
            </div>
          </ParamsRow>

          <div className="flex flex-col gap-1 text-ui-10p5 leading-ui-14 text-muted-foreground/70">
            <p>{t("studio.params.trainableScope.tensorsHint")}</p>
            <p>
              {modelSize
                ? t("studio.params.trainableScope.modelSize", {
                    size: formatParamCount(modelSize),
                  })
                : t("studio.params.trainableScope.noModelSize")}
            </p>
            {issues.includes("layerOrder") ? (
              <p role="alert" className="text-destructive">
                {t("studio.params.trainableScope.layerOrder")}
              </p>
            ) : null}
            {issues.includes("sizeOrder") ? (
              <p role="alert" className="text-destructive">
                {t("studio.params.trainableScope.sizeOrder")}
              </p>
            ) : null}
          </div>

          <div className="flex items-center justify-between gap-3">
            <p className="text-ui-10p5 leading-ui-14 text-muted-foreground">
              {t("studio.params.trainableScope.summary", {
                layers: describeLayers(t, scope),
                tensors: describeTensors(t, scope),
              })}
            </p>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={
                disabled || !hasTrainableScopeBounds(store.trainableScope)
              }
              onClick={() => store.setTrainableScope(null)}
            >
              {t("studio.params.trainableScope.reset")}
            </Button>
          </div>
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}
