"""Colours and axis style shared by the figures."""
from __future__ import annotations

# Categorical colours in fixed order; a method keeps its colour across panels.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY = "#8a8981"
INK, MUTED, GRID = "#1a1a19", "#5f5e58", "#e4e3dd"


def style_axis(axis, title: str, grid: str = "both") -> None:
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    axis.grid(axis=grid, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=MUTED)
