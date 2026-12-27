# SPDX-License-Identifier: Apache-2.0
"""Blender 5.4 Extension entrypoint for NeDO Hybrid Physics."""

from __future__ import annotations

from . import api, express_tools, operators, properties, ui


def register() -> None:
    properties.register()
    operators.register()
    ui.register()
    express_tools.register_helper_overlay()


def unregister() -> None:
    express_tools.unregister_helper_overlay()
    ui.unregister()
    operators.unregister()
    properties.unregister()
