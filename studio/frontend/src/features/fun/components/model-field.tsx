// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HubPickerField, type PickerMode } from "../components/hub-picker-field";
import { type ReactElement, useState } from "react";

export function ModelField({
  value,
  onChange,
  mode = "hub",
  onModeChange,
  placeholder = "owner/name or C:\\models\\checkpoint",
}: {
  value: string;
  onChange: (value: string) => void;
  mode?: PickerMode;
  onModeChange?: (mode: PickerMode) => void;
  placeholder?: string;
}): ReactElement {
  const [localMode, setLocalMode] = useState<PickerMode>(mode);
  return (
    <HubPickerField
      kind="model"
      value={value}
      onChange={onChange}
      mode={localMode}
      onModeChange={(next) => {
        setLocalMode(next);
        onModeChange?.(next);
      }}
      placeholder={placeholder}
    />
  );
}
