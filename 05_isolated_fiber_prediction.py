import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
from scipy.interpolate import interp1d

import figure_style as fs

HERE = os.path.dirname(os.path.abspath(__file__))

EXPERIMENTAL_ISOLATED_FIBER_RATIO = 0.2832              # mean of three embryos (Fig. 6 data)
EXPERIMENTAL_DENSITY_0_3UM = [1.4807, 1.4708, 1.6428]  # individual embryos (Fig. 4i)

DISTANCE_BINS = ["0.0_3.0um", "3.0_6.0um", "6.0_9.0um", "9.0_12.0um", "12.0_15.0um",
                 "15.0_18.0um", "18.0_21.0um", "21.0_24.0um", "24.0_27.0um", "27.0_30.0um"]
DENSITY_COLS = [f"normalized_cell_density_{b}" for b in DISTANCE_BINS]
BAND_LOWER = np.arange(1.0, 4.0, 0.25)
BAND_UPPER = BAND_LOWER + 0.25
BAND_MID = BAND_LOWER + 0.125


def band_summary(df):
    ratio = df["celltype_ratio"]
    rows = []
    for lower, upper in zip(BAND_LOWER, BAND_UPPER):
        mask = ((ratio >= lower) & (ratio <= upper)) | ((ratio >= 1.0 / upper) & (ratio <= 1.0 / lower))
        sub = df[mask]
        row = {"band_lower": lower, "band_upper": upper, "n": len(sub),
               "isolated_mean": sub["isolated_fiber_ratio"].mean(),
               "isolated_std": sub["isolated_fiber_ratio"].std()}
        for col, b in zip(DENSITY_COLS, DISTANCE_BINS):
            row[f"density_mean_{b}"] = sub[col].mean()
            row[f"density_std_{b}"] = sub[col].std()
            row[f"density_q025_{b}"] = sub[col].quantile(0.025)
            row[f"density_q975_{b}"] = sub[col].quantile(0.975)
        rows.append(row)
    return pd.DataFrame(rows)


def predict(summary):
    """Allocation ratio from the experimental isolated fiber ratio, then the 0-3 um density at that ratio."""
    valid = summary["isolated_mean"].notna().to_numpy()
    iso_mean = summary["isolated_mean"].to_numpy()
    d0_mean = summary["density_mean_0.0_3.0um"].to_numpy()
    predicted_ratio = float(interp1d(iso_mean[valid], BAND_MID[valid],
                                     kind="linear", fill_value="extrapolate")(EXPERIMENTAL_ISOLATED_FIBER_RATIO))
    predicted_density = float(interp1d(BAND_MID[valid], d0_mean[valid],
                                       kind="linear", fill_value="extrapolate")(predicted_ratio))
    return predicted_ratio, predicted_density


def prediction_range(summary, predicted_ratio):
    """95% range of the 0-3 um density at the predicted ratio: the 2.5th and 97.5th percentiles across the
    simulated conditions in each band, interpolated in the same way as the mean."""
    valid = summary["isolated_mean"].notna().to_numpy()
    return tuple(float(interp1d(BAND_MID[valid], summary[f"density_{q}_0.0_3.0um"].to_numpy()[valid],
                                kind="linear", fill_value="extrapolate")(predicted_ratio))
                 for q in ("q025", "q975"))


def actual_arrow(ax, y, color, label=None):
    """Open arrowhead left of the y axis pointing at y."""
    ax.annotate("", xy=(0, y), xytext=(-0.09, y), xycoords=ax.get_yaxis_transform(),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", fc="white", ec=color, lw=1),
                annotation_clip=False)
    if label:
        ax.text(-0.1, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", color=color)


def guide_lines(ax, x, y):
    ax.plot([ax.get_xlim()[0], x], [y, y], ":", color=fs.TEAL, lw=1)
    ax.plot([x, x], [y, ax.get_ylim()[0]], ":", color=fs.TEAL, lw=1)


def plot(summary, predicted_ratio, predicted_density, path_stem):
    """Extended Data Fig. 7e, f."""
    fig = fs.new_figure(90, 104)
    tick_x = np.append(BAND_LOWER, BAND_UPPER[-1])
    tick_labels = [f"{v:g}" for v in tick_x]

    # (e) allocation ratio band vs isolated fiber ratio
    ax = fs.add_axes(fig, 24, 6, 61, 35)
    ax.errorbar(BAND_MID, summary["isolated_mean"], yerr=summary["isolated_std"], fmt="o-", color=fs.MAGENTA,
                ms=4, lw=1.5, capsize=2, elinewidth=1)
    ax.set_xlim(1, 4)
    ax.set_ylim(0, 1)
    ax.set_xticks(tick_x)
    ax.set_xticklabels(tick_labels, fontsize=7)
    ax.set_ylabel("Isolated fiber ratio")
    ax.yaxis.set_label_coords(-0.26, 0.5)
    guide_lines(ax, predicted_ratio, EXPERIMENTAL_ISOLATED_FIBER_RATIO)
    actual_arrow(ax, EXPERIMENTAL_ISOLATED_FIBER_RATIO, fs.TEAL, "Actual")
    fs.panel_letter(fig, "e", 3, 0)

    # (f) allocation ratio band vs normalized relative density in each distance bin
    ax = fs.add_axes(fig, 24, 54, 61, 38)
    cmap = matplotlib.colormaps["viridis"]
    low, high = prediction_range(summary, predicted_ratio)
    bottom, top = low, high
    for j, b in enumerate(DISTANCE_BINS):
        color = cmap(j / (len(DISTANCE_BINS) - 1))
        m = summary[f"density_mean_{b}"].to_numpy()
        sd = summary[f"density_std_{b}"].to_numpy()
        ax.fill_between(BAND_MID, m - sd, m + sd, color=color, alpha=0.15, lw=0)
        ax.plot(BAND_MID, m, "-", color=color, lw=1.5, label=b.replace("_", "-").replace(".0", "").replace("um", " \u00b5m"))
        bottom, top = min(bottom, np.nanmin(m - sd)), max(top, np.nanmax(m + sd))
    ax.axhline(1.0, color="gray", lw=0.6, ls="--")
    ax.set_xlim(1, 4)
    ax.set_ylim(np.floor((bottom - 0.1) * 5) / 5, np.ceil((top + 0.6) * 5) / 5)  # room for the legend
    # labels only at 1 and 2 so that the arrows of the experimental values do not cover them
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    ax.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.yaxis.set_major_formatter("{x:.1f}")
    ax.set_xticks(tick_x)
    ax.set_xticklabels(tick_labels, fontsize=7)
    ax.set_xlabel("Ratio of # neurons in the two kinds of fibers")
    ax.set_ylabel("Normalized relative density")
    ax.yaxis.set_label_coords(-0.26, 0.5)
    ax.legend(ncol=4, loc="upper left", handlelength=1.0, handletextpad=0.3, columnspacing=0.6, borderpad=0.4,
              labelspacing=0.3, fancybox=False,
              edgecolor="black").get_frame().set_linewidth(0.5)
    guide_lines(ax, predicted_ratio, predicted_density)
    for v in EXPERIMENTAL_DENSITY_0_3UM:
        actual_arrow(ax, v, fs.ACTUAL_CYAN)
    ax.text(-0.11, np.mean(EXPERIMENTAL_DENSITY_0_3UM), "Actual", transform=ax.get_yaxis_transform(),
            ha="right", va="center", color=fs.ACTUAL_CYAN)
    actual_arrow(ax, predicted_density, fs.TEAL)
    # 95% range drawn as a band reaching the y axis, so that it can be compared with the experimental values
    ax.fill_between([ax.get_xlim()[0], predicted_ratio], low, high, color=fs.TEAL, alpha=0.2, lw=0, zorder=0.5)
    ax.errorbar(predicted_ratio, predicted_density, yerr=[[predicted_density - low], [high - predicted_density]],
                fmt="o", color=fs.TEAL, ms=3.5, lw=2, capsize=3, capthick=1.5, zorder=4)
    ax.text(predicted_ratio + 0.08, high, "Prediction\n(95% range)", color=fs.TEAL, va="center",
            linespacing=0.9)
    fs.panel_letter(fig, "f", 3, 48)
    fs.save(fig, path_stem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(HERE, "data", "grid_search_results.csv"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fs.apply_style()

    df = pd.read_csv(args.csv)
    print(f"{len(df)} simulations")

    summary = band_summary(df)
    summary.to_csv(os.path.join(args.out_dir, "ed_fig7e-f_band_summary.csv"), index=False)

    predicted_ratio, predicted_density = predict(summary)
    print(f"isolated fiber ratio {EXPERIMENTAL_ISOLATED_FIBER_RATIO} -> allocation ratio {predicted_ratio:.4f}")
    print(f"predicted 0-3 um normalized relative density: {predicted_density:.4f}")
    print("95%% range at the predicted ratio: %.3f-%.3f" % prediction_range(summary, predicted_ratio))
    print(f"experimental values: {EXPERIMENTAL_DENSITY_0_3UM}")

    plot(summary, predicted_ratio, predicted_density,
         os.path.join(args.out_dir, "ed_fig7e-f_isolated_fiber_prediction"))
    print("saved to", args.out_dir)


if __name__ == "__main__":
    main()
