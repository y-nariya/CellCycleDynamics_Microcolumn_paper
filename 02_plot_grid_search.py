# fig 3d, 3e, 3j-o

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import figure_style as fs
import simulation_model as sm

HERE = os.path.dirname(os.path.abspath(__file__))

# (column, title, x-axis caption as (left word, right word) joined by an arrow pointing to the words, x limits, ticks)
PANELS = [
    ("cycle_diff", "(1) Phase difference\nof cell cycle", ("Small", "Large"), (0, 0.5), [0, 0.5]),
    ("cyclerandomness", "(2) Phase variation of\ncell cycle", ("Small", "Large"), (0, 0.5), [0, 0.5]),
    ("IPratio", "(3) Generation ratio\nof IP", (None, "More IP"), (0, 0.5), [0, 0.5]),
    ("tangentialmigrationprob", "(4) Frequency of\ntangential migration", ("Low", "High"), (0, 0.5), [0, 0.5]),
    ("tangentialmigrationcellcycle", "(5) Phase specificity of\ntangential migration", ("Specific", None),
     (0, 1), [0, 0.5, 1]),
    ("trapeffectiveheight", "(6) Time of\naxon trapping", None, (27.5, 48), [30, 36, 48]),
]
CAPTION_Y = -0.12  # axes fraction
PANEL_LETTERS = "jklmno"
# trapeffectiveheight (bins) -> trapping starts (108 + value) / 3 h after generation; 360 = no trapping.
# "No trap" is drawn left of an axis break on the hour axis.
TRAP_X = {360: 30, 0: 36, 36: 48}
TRAP_TICK_LABELS = ["No trap", "36", "48"]
TRAP_BREAK_X = 33
XLABEL = "Ratio of # neurons in the two kinds of fibers"
YLABEL = "Ratio of # neurons in the two kinds of fibers"
YLIM = (0, 8)  # values above the top are drawn as triangles at the top edge
HIST_INSET_MIN = 3.0  # inset of the histogram for the sparse tail


def upper_tail(values, stat):
    if stat == "q95":
        return values.quantile(0.95)
    # mean of the top 5% of conditions
    return values[values >= values.quantile(0.95)].mean()


def plot_generation_probability(path_stem):
    """Fig. 3d."""
    fig = fs.new_figure(76, 34)
    ax = fs.add_axes(fig, 17, 8, 36, 11)
    t = np.arange(sm.N_TIME_BINS) / sm.BINS_PER_HOUR
    ax.plot(t, sm.CELL_GENERATION_PROB, "-", color=fs.ORANGE, lw=2, clip_on=False)
    fs.arrow_time_axis(ax, sm.TOTAL_HOURS)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 1])
    ax.tick_params(axis="y", direction="in")
    ax.set_ylabel("Proportion of\ncell generation", linespacing=0.9)
    # bracket below the axis: 360 bins
    trans = ax.get_xaxis_transform()
    ax.plot([0, sm.TOTAL_HOURS], [-0.6, -0.6], color="black", lw=0.6, transform=trans, clip_on=False)
    for x in (0, sm.TOTAL_HOURS):
        ax.plot([x, x], [-0.6, -0.5], color="black", lw=0.6, transform=trans, clip_on=False)
    ax.text(sm.TOTAL_HOURS / 2, -0.65, f"{sm.N_TIME_BINS} bins", transform=trans, ha="center", va="top")
    fs.panel_letter(fig, "d", 0, 0)
    fs.save(fig, path_stem)


def add_tail_inset(ax, values, bins):
    inset = ax.inset_axes([0.45, 0.42, 0.52, 0.52])
    inset.hist(values, bins=bins[bins >= HIST_INSET_MIN], color=fs.PURPLE)
    inset.set_xlim(HIST_INSET_MIN, bins[-1])
    inset.set_xticks(np.arange(4, bins[-1] + 1, 2))
    inset.tick_params(labelsize=6)
    for side in ("top", "right"):
        inset.spines[side].set_visible(True)
    fs.zoom_lines(ax, inset, HIST_INSET_MIN, bins[-1])
    return inset


def plot_histogram(bias, path_stem):
    """Fig. 3e."""
    fig = fs.new_figure(72, 62)
    ax = fs.add_axes(fig, 15, 7, 53, 42)
    bins = np.arange(1, 13, 1.0)
    counts, _, _ = ax.hist(bias, bins=bins, color=fs.PURPLE)
    ax.set_xlim(0, 12)
    ax.set_xticks(range(0, 13, 2))
    ax.set_ylim(0, max(2000, np.ceil(counts.max() / 500) * 500))
    ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 1, 500))
    ax.set_xlabel(XLABEL)
    ax.set_ylabel("Frequency")
    ax.annotate("", xy=(5.5, 0.1), xytext=(4.2, 0.1), xycoords=("data", "axes fraction"),
                arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.12", lw=0.6, color="black"))
    ax.text(5.6, 0.1, "Biased allocation", transform=ax.get_xaxis_transform(), va="center")
    add_tail_inset(ax, bias, bins)
    fs.panel_letter(fig, "e", 0, 0)
    fs.save(fig, path_stem)


def arrow_caption(ax, left, right):
    """x-axis caption drawn as words joined by one continuous arrow (Fig. 3j-n)."""
    ends = []
    for word, x, ha, corner in ((left, -0.05, "left", 1), (right, 1.05, "right", 0)):
        if word is None:
            ends.append(((x, CAPTION_Y), "axes fraction", ""))
        else:
            text = ax.text(x, CAPTION_Y, word, transform=ax.transAxes, ha=ha, va="center")
            ends.append(((corner, 0.5), text, "<" if corner else ">"))
    (xy_a, coords_a, head_a), (xy_b, coords_b, head_b) = ends
    style = f"{head_a.replace('<', '<|')}-{head_b.replace('>', '|>')},head_length=0.3,head_width=0.12"
    ax.annotate("", xy=xy_b, xycoords=coords_b, xytext=xy_a, textcoords=coords_a, annotation_clip=False,
                arrowprops=dict(arrowstyle=style, lw=0.6, color="black", shrinkA=1.5, shrinkB=1.5))


def plot_parameter_dependence(df, stat_name, path_stem):
    """Fig. 3j-o."""
    fig = fs.new_figure(183, 88)
    lefts = [9.7, 38.3, 66.9, 95.5, 124.1, 152.7]
    for i, (left, letter, (key, title, caption, xlim, ticks)) in enumerate(zip(lefts, PANEL_LETTERS, PANELS)):
        ax = fs.add_axes(fig, left, 13, 23, 62)
        sub = df[[key, "bias"]].dropna()
        if key == "trapeffectiveheight":
            levels = list(TRAP_X)
            x = sub[key].map(TRAP_X).to_numpy()
            x_line = [TRAP_X[v] for v in levels]
            tick_labels = TRAP_TICK_LABELS
        else:
            levels = sorted(sub[key].unique())
            x = sub[key].to_numpy()
            x_line = levels
            tick_labels = [f"{v:g}" for v in ticks]
        stat = sub.groupby(key)["bias"].apply(lambda s: upper_tail(s, stat_name)).reindex(levels)

        y = sub["bias"].to_numpy()
        above = y > YLIM[1]
        ax.plot(x[~above], y[~above], ".", color="gray", ms=1.5, mew=0, alpha=0.6, zorder=1, clip_on=False)
        ax.plot(x[above], np.full(above.sum(), YLIM[1]), "^", color="gray", ms=2.5, mew=0,
                zorder=2, clip_on=False)
        ax.plot(x_line, stat.values, "o-", color=fs.BLUE, lw=1.5, ms=3.5, mfc="white", mew=1,
                zorder=3, clip_on=False)
        ax.set_xlim(*xlim)
        ax.set_ylim(*YLIM)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        if key == "trapeffectiveheight":
            # "No trap" starts a little below the tick so that the tick does not cover it
            ax.set_xticklabels([""] + tick_labels[1:])
            ax.text(TRAP_X[360] - 0.3, -0.05, tick_labels[0], transform=ax.get_xaxis_transform(), rotation=-60,
                    rotation_mode="anchor", ha="left", va="center")
            # axis break drawn as a gap in the x axis (no white box that could cover the tick labels)
            ax.spines["bottom"].set_visible(False)
            for x0, x1 in ((xlim[0], TRAP_BREAK_X - 1), (TRAP_BREAK_X + 1, xlim[1])):
                ax.plot([x0, x1], [0, 0], color="black", lw=matplotlib.rcParams["axes.linewidth"],
                        transform=ax.get_xaxis_transform(), clip_on=False, solid_capstyle="butt")
            ax.text(TRAP_BREAK_X, 0, "//", transform=ax.get_xaxis_transform(), ha="center", va="center")
            ax.text(1.07, -0.035, "(h)", transform=ax.transAxes, ha="left", va="top")
        if caption:
            arrow_caption(ax, *caption)
        ax.set_title(title, pad=4, linespacing=1.0)
        if i == 0:
            ax.set_ylabel(YLABEL)
        else:
            ax.set_yticklabels([])
        fs.panel_letter(fig, letter, left - 4, 0)
    fs.save(fig, path_stem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(HERE, "data", "grid_search_results.csv"))
    parser.add_argument("--stat", choices=["q95", "top5_mean"], default="top5_mean",
                        help="blue line: 95th percentile or mean of the top 5%% per parameter value")
    parser.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fs.apply_style()

    plot_generation_probability(os.path.join(args.out_dir, "fig3d_generation_probability"))

    df = pd.read_csv(args.csv)
    df["bias"] = np.maximum(df["celltype_ratio"], 1.0 / df["celltype_ratio"])
    print(f"{len(df)} simulations")
    plot_histogram(df["bias"], os.path.join(args.out_dir, "fig3e_ratio_histogram"))
    plot_parameter_dependence(df, args.stat, os.path.join(args.out_dir, "fig3j-o_parameter_dependence"))
    print("saved to", args.out_dir)


if __name__ == "__main__":
    main()
