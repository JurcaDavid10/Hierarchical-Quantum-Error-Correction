"""Publication figures for the Hamming [7,4,3] reliability experiments.

Render saved measurements. No random draws or interactive pyplot state.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

INK = "#162F44"
SLATE = "#455E70"
GRID = "#DBE4E8"
TEAL = "#006D72"
ORANGE = "#B54916"
VIOLET = "#604791"
PALE = "#CDDFE8"
NOISE = "Physical bit-flip probability"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelpad": 8,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2.4,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": None,
}


@dataclass(frozen=True)
class Results:
    weights: pd.DataFrame
    channel: pd.DataFrame
    crossover: float
    intervals: pd.DataFrame
    pairs: pd.DataFrame
    trials: int


def _page(number, method, title, caption, note):
    fig = Figure(figsize=(10, 6.25))
    fig.text(
        0.055,
        0.932,
        f"HAMMING [7,4,3]    /    {method}",
        color=TEAL,
        weight="bold",
        size=10,
    )
    fig.text(0.945, 0.932, f"FIG. {number:02d}", ha="right", color=SLATE, size=10)
    fig.text(0.053, 0.855, title, weight="bold", size=21)
    fig.text(0.055, 0.795, caption, size=11.5, color=SLATE)
    fig.add_artist(Line2D([0.055, 0.945], [0.104, 0.104], color=GRID, lw=1))
    fig.text(0.055, 0.048, note, size=10.5, color=INK)
    return fig


def _noise_axis(ax, ylabel, maximum):
    ax.set(xlim=(0, 0.5), xlabel=NOISE, ylabel=ylabel, ylim=(0, maximum))
    ax.set_xticks(np.arange(6) * 0.1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")


def _comparison(ax, coded, uncoded):
    ax.plot(coded.index, coded, color=TEAL, label="Hamming [7,4,3]")
    ax.plot(coded.index, uncoded, color=ORANGE, ls="--", label="Uncoded")
    ax.legend(loc="upper left", handlelength=2.7)


def error_weights(data):
    w = data.weights
    fig = _page(
        1,
        "EXHAUSTIVE ENUMERATION",
        "Recovery by number of flipped bits",
        f"All {w.cases.sum():,} combinations of 16 four-bit messages and 128 error masks.",
        "The decoder recovers all messages with zero or one flip. Two or more flips always cause a message error.",
    )
    ax = fig.add_axes([0.13, 0.23, 0.815, 0.455])
    bottom = np.zeros(len(w))
    for key, label, color in [
        ("recovered", "Recovered", TEAL),
        ("miscorrected", "Miscorrected", ORANGE),
        ("undetected", "Undetected error", VIOLET),
    ]:
        ax.bar(w.index, w[key], bottom=bottom, color=color, label=label, width=0.69)
        bottom += w[key].to_numpy()
    for weight, row in w.iterrows():
        ax.text(weight, row.cases + 10, str(row.cases), ha="center", weight="bold")
        if row.undetected and row.miscorrected:
            ax.text(
                weight,
                row.miscorrected / 2,
                str(row.miscorrected),
                ha="center",
                va="center",
                color="white",
            )
            ax.text(
                weight,
                row.cases - row.undetected / 2,
                str(row.undetected),
                ha="center",
                va="center",
                color="white",
            )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncols=3)
    ax.set(
        xticks=w.index,
        xlabel="Flipped bits per seven-bit codeword",
        ylabel="Message and mask combinations",
        ylim=(0, 625),
    )
    ax.grid(axis="y")
    return fig


def message_failure(data):
    c = data.channel
    at_ten = c.loc[0.1]
    fig = _page(
        2,
        "EXACT CHANNEL MODEL",
        "How often does a message fail?",
        "A message fails if any data bit is wrong. Both methods carry four data bits. Hamming adds three parity bits.",
        f"At 10% noise, coding reduces message failure from {at_ten.uncoded_message_failure:.2%} "
        f"to {at_ten.failure:.2%} under ideal decoding.",
    )
    ax = fig.add_axes([0.14, 0.23, 0.785, 0.50])
    _noise_axis(ax, "Message failure probability", 1)
    _comparison(ax, c.failure, c.uncoded_message_failure)
    ax.vlines(0.1, at_ten.failure, at_ten.uncoded_message_failure, lw=1.2, color=SLATE)
    for value, color, offset in [
        (at_ten.failure, TEAL, (13, -14)),
        (at_ten.uncoded_message_failure, ORANGE, (-46, 22)),
    ]:
        ax.plot(0.1, value, "o", ms=8, color=color, mec="white")
        ax.annotate(
            f"{value:.2%}",
            (0.1, value),
            offset,
            textcoords="offset points",
            color=color,
            weight="bold",
        )
    return fig


def bit_error_rate(data):
    c = data.channel
    root = data.crossover
    gap = (c.data_ber - c.index) * 100
    fig = _page(
        3,
        "EXACT CHANNEL MODEL",
        "When does coding reduce bit errors?",
        f"The decoded and uncoded information-bit error rates cross at a physical flip probability of {root:.4%}.",
        f"At 25% noise, coding raises the bit error rate by {gap.loc[0.25]:.2f} percentage points "
        "even though fewer messages fail.",
    )
    ax = fig.add_axes([0.12, 0.23, 0.345, 0.49])
    _noise_axis(ax, "Information-bit error rate", 0.5)
    _comparison(ax, c.data_ber, c.index)
    ax.plot(root, root, "o", ms=8, color=INK, mec="white")
    delta = fig.add_axes([0.595, 0.23, 0.345, 0.49])
    delta.set(
        xlim=(0, 0.5),
        xlabel=NOISE,
        ylabel="Coded minus uncoded (percentage points)",
        ylim=(-4, 4),
    )
    delta.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    delta.grid(axis="y")
    delta.axhline(0, color=SLATE, lw=1)
    delta.axvline(root, color=SLATE, lw=1, ls=":")
    for mask, color in [(gap <= 0, TEAL), (gap >= 0, ORANGE)]:
        delta.fill_between(
            c.index, gap, 0, where=mask, color=color, alpha=0.16, interpolate=True
        )
    delta.plot(c.index, gap, color=INK, lw=2)
    delta.plot(root, 0, "o", color=INK, mec="white", ms=8)
    delta.annotate(
        f"{root:.4%}",
        (root, 0),
        (-6, 14),
        ha="right",
        textcoords="offset points",
        weight="bold",
    )
    delta.text(0.37, 1.36, "Higher", color=ORANGE, weight="bold", ha="center")
    delta.text(0.09, -1.6, "Lower", color=TEAL, weight="bold", ha="center")
    return fig


def error_classes(data):
    c = data.channel
    fixed = c.detected - c.miscorrected
    clean = c.success - fixed
    fig = _page(
        4,
        "EXACT CHANNEL MODEL",
        "Which errors escape correction?",
        "A nonzero syndrome triggers a correction attempt. The attempt can restore the message or miscorrect it.",
        "An undetected error changes the message without triggering a correction. The four outcomes sum to 100%.",
    )
    ax = fig.add_axes([0.133, 0.23, 0.46, 0.49])
    _noise_axis(ax, "Share of transmissions", 1)
    outcomes = [
        ("No flips", clean, PALE),
        ("Corrected", fixed, TEAL),
        ("Miscorrected", c.miscorrected, ORANGE),
        ("Undetected", c.undetected, VIOLET),
    ]
    ax.stackplot(
        c.index,
        *(values for _, values, _ in reversed(outcomes)),
        colors=[color for _, _, color in reversed(outcomes)],
        lw=0.7,
        edgecolor="white",
    )
    tab = fig.add_axes([0.63, 0.23, 0.323, 0.49])
    tab.set_axis_off()
    tab.text(0, 0.92, "Physical flip probability", weight="bold")
    for x, p in [(0.725, 0.1), (0.995, 0.25)]:
        tab.text(x, 0.765, f"{p:.0%}", ha="right", weight="bold")
    tab.axhline(0.718, color=GRID, lw=1)
    for index, (label, values, color) in enumerate(outcomes):
        y = 0.615 - index * 0.16
        tab.add_patch(Rectangle((0, y - 0.027), 0.041, 0.054, color=color))
        tab.text(0.065, y, label, va="center", size=10.5)
        for x, p in [(0.725, 0.1), (0.995, 0.25)]:
            tab.text(x, y, f"{values.loc[p]:.2%}", ha="right", va="center", size=10.5)
    return fig


METRICS = {
    "uncoded_message_failure": "Uncoded failure",
    "failure": "Coded failure",
    "success": "Recovery",
    "detected": "Detection",
    "miscorrected": "Miscorrection",
    "undetected": "Undetected error",
    "uncoded_ber": "Uncoded bit error",
    "data_ber": "Data bit error",
    "residual_ber": "Codeword bit error",
}


def monte_carlo(data):
    ci = data.intervals
    missed = ci[~ci.contains_exact]
    note = f"{len(ci) - len(missed)} of {len(ci)} pointwise 95% intervals contain the exact rate."
    if len(missed) == 1:
        row = missed.iloc[0]
        distance = max(row.exact - row.upper, row.lower - row.exact)
        note += f" The outlined interval excludes its reference by {distance * 1e6:.1f} ppm."
    elif len(missed):
        note += " Outlined cells mark missed references."
    fig = _page(
        5,
        "MONTE CARLO VALIDATION",
        "Monte Carlo estimates versus exact rates",
        "Estimate minus exact rate, rounded to the nearest part per million (ppm). "
        f"{data.trials:,} trials per column.",
        note,
    )
    errors = (
        ci.assign(ppm=(ci.estimate - ci.exact) * 1e6)
        .pivot(index="metric", columns="physical_p", values="ppm")
        .loc[list(METRICS)]
    )
    ax = fig.add_axes([0.24, 0.235, 0.705, 0.479])
    limit = max(1, np.abs(errors.to_numpy()).max())
    norm = TwoSlopeNorm(0, -limit, limit)
    cmap = LinearSegmentedColormap.from_list("signed", [TEAL, "#F2F5F7", ORANGE])
    # Vector cells keep both the outlines and the text sharp in the PDF.
    ax.pcolormesh(errors.to_numpy(), cmap=cmap, norm=norm, edgecolors="white", lw=1.5)
    for (i, j), value in np.ndenumerate(errors.to_numpy()):
        ax.text(
            j + 0.5,
            i + 0.5,
            f"{round(value):+d}".replace("-", "−") if round(value) else "0",
            color="white" if abs(value) > 0.74 * limit else INK,
            size=10,
            va="center",
            ha="center",
        )
    for row in missed.itertuples():
        x = errors.columns.get_loc(row.physical_p)
        y = errors.index.get_loc(row.metric)
        ax.add_patch(Rectangle((x, y), 1, 1, fill=False, lw=2.3, ec=INK))
    ax.set_xticks(
        np.arange(len(errors.columns)) + 0.5,
        [f"{p * 100:g}%" for p in errors.columns],
        fontsize=10,
    )
    ax.set_yticks(np.arange(len(errors)) + 0.5, list(METRICS.values()))
    ax.set_xlabel(NOISE)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    return fig


DIRECTIONS = {
    "lower": (TEAL, "o", "Lower with coding"),
    "higher": (ORANGE, "s", "Higher with coding"),
    "unresolved": (SLATE, "D", "Unresolved"),
}


def _forest(ax, rows, title, *, labels=True):
    y = np.arange(len(rows))
    ax.axvline(0, lw=1.1, color=SLATE, ls="--")
    ax.grid(axis="x")
    ax.set_title(title, fontsize=11, weight="bold", pad=10)
    ax.set_yticks(y, [f"{p * 100:g}%" for p in rows.index])
    ax.tick_params(labelleft=labels)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.tick_params(axis="x", labelsize=10)
    lo = min(0, rows.lower.min()) * 100
    hi = max(0, rows.upper.max()) * 100
    pad = (hi - lo) * 0.075
    ax.set_xlim(lo - pad, hi + pad)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    for i, row in enumerate(rows.itertuples()):
        color, marker, _ = DIRECTIONS[row.coded_error]
        ax.errorbar(
            row.estimate * 100,
            i,
            xerr=[
                [100 * (row.estimate - row.lower)],
                [100 * (row.upper - row.estimate)],
            ],
            fmt=marker,
            ms=5,
            color=color,
            capsize=3,
            elinewidth=1.7,
            capthick=1.4,
        )


def paired_differences(data):
    pairs = data.pairs
    inside = pairs.contains_exact.sum()
    fig = _page(
        6,
        "PAIRED COMPARISONS",
        "Can the experiment resolve a coding advantage?",
        "Coded minus uncoded rates in percentage points. Bars show pointwise 95% intervals on three different scales.",
        f"{inside} of {len(pairs)} intervals contain their exact differences. "
        "If an interval includes zero, the direction remains unresolved.",
    )
    failure = pairs[pairs.metric == "failure"].set_index("physical_p")
    ber = pairs[pairs.metric == "data_ber"].set_index("physical_p")
    ax = fig.add_axes([0.135, 0.255, 0.252, 0.411])
    _forest(ax, failure, "Message failure")
    ax.set_ylabel(NOISE)
    _forest(
        fig.add_axes([0.427, 0.255, 0.24, 0.411]), ber, "Data bit errors", labels=False
    )
    zoom = fig.add_axes([0.766, 0.255, 0.18, 0.411])
    detail = ber.loc[[0.211, 0.212]]
    _forest(zoom, detail, "Data bit errors (detail)")
    for i, row in enumerate(detail.itertuples()):
        label = f"[{row.lower * 100:+.3f}, {row.upper * 100:+.3f}]".replace("-", "−")
        zoom.annotate(
            label,
            (0.5, i),
            xycoords=("axes fraction", "data"),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            size=9.5,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )
    handles = [
        Line2D([], [], color=color, marker=marker, lw=1.5, label=label)
        for color, marker, label in DIRECTIONS.values()
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.53, 0.154), ncols=3)
    return fig


FIGURES = {
    "01_error_weights": error_weights,
    "02_message_failure": message_failure,
    "03_bit_error_rate": bit_error_rate,
    "04_error_classes": error_classes,
    "05_monte_carlo": monte_carlo,
    "06_paired_differences": paired_differences,
}
