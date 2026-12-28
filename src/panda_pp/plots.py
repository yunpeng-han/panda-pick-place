"""Figures for the results folder."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES, INK, INK2, GRID, BAND = "#257de0", "#191919", "#666666", "#e4e4e4", "#f5f5f5"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "font.size": 10, "text.color": INK, "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
})


def _phase_bands(ax, t, phase, labels=False):
    edges = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    starts, ends = np.r_[0, edges], np.r_[edges, len(t) - 1]
    for i, (a, b) in enumerate(zip(starts, ends)):
        if i % 2:
            ax.axvspan(t[a], t[b], color=BAND, lw=0, zorder=0)
        if labels:
            ax.text((t[a] + t[b]) / 2, 1.02, phase[a].lower(), rotation=40, fontsize=8,
                    color=INK2, transform=ax.get_xaxis_transform(), ha="left", va="bottom")


def plot_tracking(tr, seed, path):
    """TCP error and the error of every joint over one run."""
    fig, axes = plt.subplots(8, 1, figsize=(10, 12), sharex=True,
                             gridspec_kw={"height_ratios": [2.4] + [1] * 7, "hspace": 0.28})
    t, tcp = tr["t"], tr["tcp_err"] * 1e3
    axes[0].plot(t, tcp, color=SERIES)
    axes[0].set_ylabel("TCP error [mm]")
    axes[0].set_ylim(0, tcp.max() * 1.18)
    peak = int(tcp.argmax())
    axes[0].annotate(f"{tcp[peak]:.1f} mm", (t[peak], tcp[peak]), xytext=(0, 5),
                     textcoords="offset points", ha="center", fontsize=9)
    _phase_bands(axes[0], t, tr["phase"], labels=True)

    err = tr["q_err"] * 1e3
    span = np.abs(err).max() * 1.1
    for i, ax in enumerate(axes[1:]):
        ax.plot(t, err[:, i], color=SERIES, lw=1.3)
        ax.set_ylim(-span, span)
        ax.set_ylabel(f"joint {i + 1}\n[mrad]")
        _phase_bands(ax, t, tr["phase"])
    axes[-1].set_xlabel("time [s]")
    axes[-1].set_xlim(t[0], t[-1])
    fig.suptitle(f"Tracking error (commanded - measured), scene {seed}: largest TCP error "
                 "of all scenes", x=0.125, y=0.955, ha="left", fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _strip(ax, rows, labels, unit, fmt, label=max):
    """One dot per scene, with the maximum (or minimum) of every row labelled."""
    rng = np.random.default_rng(0)
    for i, values in enumerate(rows):
        ax.scatter(values, i + rng.uniform(-0.16, 0.16, len(values)), s=42, color=SERIES,
                   edgecolor="white", linewidth=1.2, alpha=0.85, zorder=3)
        x, side = label(values), 9 if label is max else -30
        ax.annotate(fmt.format(x), (x, i), xytext=(side, 0), textcoords="offset points",
                    va="center", ha="left" if side > 0 else "right", fontsize=9)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(unit)


def plot_error_summary(results, path):
    """Largest errors of every scene, per joint and in Cartesian space."""
    m = [r.metrics for r in results]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.42})
    _strip(a, np.array([x["max_joint_error_mrad"] for x in m]).T,
           [f"joint {i}" for i in range(1, 8)], "largest joint error in a run [mrad]", "{:.1f}")
    a.set_title("Joint tracking error")
    keys = {"max_tcp_error_line_mm": "TCP,\nstraight lines", "max_tcp_error_free_mm": "TCP,\nfree motion",
            "max_arm_deviation_free_mm": "whole arm,\nfree motion"}
    _strip(b, [[x[k] for x in m] for k in keys], list(keys.values()),
           "largest position error in a run [mm]", "{:.1f}")
    b.set_title("Position error")
    fig.suptitle(f"One dot per scene, {len(m)} scenes; the number is the maximum", x=0.125,
                 y=1.03, ha="left", fontsize=10, color=INK2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_controller_comparison(groups, path):
    """groups: {controller name: results}. One dot per scene."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, key, title in ((axes[0], "max_arm_deviation_free_mm", "Whole arm, free motion"),
                           (axes[1], "max_tcp_error_line_mm", "TCP, straight lines")):
        _strip(ax, [[r.metrics[key] for r in rs] for rs in groups.values()], list(groups),
               "largest deviation in a run [mm]", "{:.2f}")
        ax.set_title(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_stage2(results, d_safe, path):
    """Measured distance to obstacles and planning times of the scenes that were executed."""
    m = [r.metrics for r in results if r.metrics["task_time_s"] > 1.0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={"wspace": 0.45})
    _strip(a, [[x["min_clearance_mm"] for x in m]], ["scenes"],
           "smallest distance to an obstacle in large motions [mm]", "{:.1f}", label=min)
    a.axvline(d_safe * 1e3, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
    a.text(d_safe * 1e3 - 0.4, -0.42, f"planned minimum {d_safe * 1e3:.0f} mm", fontsize=9,
           color=INK2, ha="right")
    a.set_xlim(0, 1.05 * max(x["min_clearance_mm"] for x in m))
    a.set_title("Measured clearance")
    _strip(b, [[x[k] for x in m] for k in ("grasp_time_s", "motion_time_s")],
           ["grasp selection", "three large motions"], "planning time per scene [s]", "{:.2f}")
    b.set_title("Planning time")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_methods(runs, path):
    """Stage 3. runs: one {method: result} per scene; scenes in which all methods succeeded."""
    runs = [s for s in runs if all(r.success for r in s.values())]
    rng = np.random.default_rng(0)

    def values(method, key):
        return np.array([s[method].metrics[key] for s in runs])

    def draw(ax, rows, labels, fmt):
        for i, x in enumerate(rows):
            if not len(x):
                continue
            ax.scatter(x, i + rng.uniform(-0.14, 0.14, len(x)), s=34, color=SERIES,
                       edgecolor="white", linewidth=1, alpha=0.7, zorder=3)
            q1, q2, q3 = np.percentile(x, [25, 50, 75])
            ax.plot([q1, q3], [i + 0.3] * 2, color=INK, lw=2, zorder=4)
            ax.plot([q2], [i + 0.3], "o", ms=7, color=INK, mec="white", mew=1.2, zorder=5)
            ax.annotate(fmt.format(q2), (q2, i + 0.3), xytext=(0, -7), textcoords="offset points",
                        ha="center", va="top", fontsize=9)
        ax.set_yticks(range(len(rows)), labels)
        ax.set_ylim(len(rows) - 0.3, -0.4)
        ax.grid(axis="y", visible=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), gridspec_kw={"wspace": 0.42, "hspace": 0.42})
    def change(key, old, new):
        percent = 100 * (values(new, key) / values(old, key) - 1)
        if (old, new) == ("A+", "B"):  # scenes with a fallback count as no change
            percent[[bool(s["B"].metrics["fallbacks"]) for s in runs]] = 0
        return np.round(percent, 1) + 0.0  # no -0.0

    pairs = [("A", "A+", "A → A+\ntiming only"), ("A+", "B", "A+ → B\npath and timing"),
             ("A", "B", "A → B\nboth")]
    blocked = values("A+", "compared_blocked")
    by_group = change("compared_duration", "A+", "B")
    names = [p[2] for p in pairs]
    for ax, title, rows, labels in (
            (axes[0, 0], "Motion time, B against A+, by blocked direct paths",
             [by_group, *(by_group[blocked == n] for n in range(3))],
             [f"all\n({len(runs)} scenes)", *(f"{n} of 2 blocked\n({(blocked == n).sum()} scenes)"
                                              for n in range(3))]),
            (axes[0, 1], "Motion time", [change("compared_duration", *p[:2]) for p in pairs], names),
            (axes[1, 0], "Acceleration changes (part of the objective of B)",
             [change("compared_smoothness", *p[:2]) for p in pairs], names)):
        draw(ax, rows, labels, "{:+.0f} %")
        ax.axvline(0, color=INK2, lw=1.2, zorder=2)
        ax.set_xlabel("change within a scene [%], negative is better")
        ax.set_title(title)
    methods = list(runs[0])
    draw(axes[1, 1], [values(m, "compared_planning_time") for m in methods], methods, "{:.2f} s")
    axes[1, 1].set_xlim(left=0)
    axes[1, 1].set_xlabel("planning time of the two motions [s]")
    axes[1, 1].set_title("Planning time")
    fig.suptitle(f"One blue dot per scene, {len(runs)} scenes; black: median and quartiles",
                 x=0.125, y=0.96, ha="left", fontsize=10, color=INK2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
