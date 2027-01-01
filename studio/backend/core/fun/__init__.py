# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fun: model experiments that do not fit the classic training flow.

Every operation here is a checkpoint transform over safetensors, so it works
without a GPU and without importing torch until a tensor actually needs it.
"""

from . import abliterate, architecture, dequantize, loopify, moeify

__all__ = ["abliterate", "architecture", "dequantize", "loopify", "moeify"]
