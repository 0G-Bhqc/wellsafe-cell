"""Shared publication-figure style helpers for WellSafe-Cell."""

from __future__ import annotations

import matplotlib
import matplotlib.text as mtext


def configure_plot_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def enforce_min_fontsize(fig, minimum: float = 8.5) -> None:
    """Raise every visible text artist to at least ``minimum`` points."""
    fig.canvas.draw()
    for text in fig.findobj(match=mtext.Text):
        if not text.get_visible() or not str(text.get_text()).strip():
            continue
        if float(text.get_fontsize()) < float(minimum):
            text.set_fontsize(float(minimum))
