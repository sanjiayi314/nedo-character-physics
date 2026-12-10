# SPDX-License-Identifier: Apache-2.0
"""Blender 5.4 Extension entrypoint for NeDO Hybrid Physics."""

from __future__ import annotations

from . import api, operators, properties, ui


def register() -> None:
    properties.register()
    operators.register()
    ui.register()


def unregister() -> None:
    ui.unregister()
    operators.unregister()
    properties.unregister()
