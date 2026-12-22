import base64
import io

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.figure import Figure

# ---- Colours 
BACKGROUND = "#1E293B"   
GRID = "#475569"
LINE = "#5EEAD4"         
THRESHOLD = "#FBBF24"    
ANOMALY = "#FF6B6B"      
TEXT = "#CBD5E1"         


def make_chart(dates, values, flags, label, threshold=None):
    dates = pd.to_datetime(dates)

    # 1) Empty chart with a dark background
    fig = Figure(figsize=(10, 3.6), facecolor=BACKGROUND)
    ax = fig.subplots()
    ax.set_facecolor(BACKGROUND)

    # 2) Main line, with a soft colour under it
    dots = "o" if len(dates) < 3 else None          # few points -> show dots
    ax.plot(dates, values, color=LINE, linewidth=1.8, marker=dots, label=label)
    ax.fill_between(dates, values, min(values), color=LINE, alpha=0.12)

    # 3) Dashed threshold line
    if threshold is not None:
        ax.axhline(threshold, color=THRESHOLD, linestyle="--", linewidth=1.3,
                   label=f"Threshold ({threshold:.3f})")
        # light red area above the threshold = "danger zone"
        ax.axhspan(threshold, max(max(values), threshold) * 1.1, color=ANOMALY, alpha=0.07)

    # 4) Red dots on anomaly days (a big faint dot behind makes a glow)
    red_dates = [d for d, f in zip(dates, flags) if f]
    red_values = [v for v, f in zip(values, flags) if f]
    if red_dates:
        ax.scatter(red_dates, red_values, color=ANOMALY, s=28, alpha=0.15, zorder=3)
        ax.scatter(red_dates, red_values, color=ANOMALY, s=7, zorder=4, label="Anomaly")

    # 5) Tidy up: soft grid, no top/right border, nice dates, grey text
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)

    ax.tick_params(colors=TEXT, labelsize=9, length=0)
    ax.ticklabel_format(style="plain", axis="y")
    ax.margins(x=0.01)

    dates_axis = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(dates_axis)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(dates_axis))

    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT, fontsize=9)

    # 6) Turn the picture into text so HTML can show it
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight", facecolor=BACKGROUND)
    return base64.b64encode(buffer.getvalue()).decode("ascii")