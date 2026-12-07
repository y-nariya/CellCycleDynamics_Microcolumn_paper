import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figure_style as fs
import simulation_model as sm

HERE = os.path.dirname(os.path.abspath(__file__))

CONDITIONS = {
    "condition1": {"cycle_diff": 0.5, "cyclerandomness": 0.01, "IPratio": 0.5,
                   "tangentialmigrationprob": 0.5, "tangentialmigrationcellcycle": 0.5,
                   "trapeffectiveheight": 0},
    "condition2": {"cycle_diff": 0.01, "cyclerandomness": 0.1, "IPratio": 0.1,
                   "tangentialmigrationprob": 1 / 36, "tangentialmigrationcellcycle": 0.2,
                   "trapeffectiveheight": 0},
}
BROWN = "#8c510a"
CYAN = "#35b6c8"


def run_condition(name, params, seed, out_dir):
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    radial_fiber_list = sm.define_radial_fibers(params["cyclerandomness"], params["cycle_diff"], rng=rng)
    cell_count, neuron_list, cc_history = sm.simulation(
        radial_fiber_list,
        params["trapeffectiveheight"],
        params["tangentialmigrationcellcycle"],
        params["tangentialmigrationprob"],
        params["IPratio"],
        record_cell_cycle=True,
    )
    types = np.array([rf.type for rf in radial_fiber_list])
    ratio = sm.celltype_ratio(cell_count, types)
    fiber_xy, neuron_xy, neuron_fiber_ids = sm.scaled_coordinates(radial_fiber_list, neuron_list, rng)
    _, normalized_density = sm.relative_density(fiber_xy, neuron_xy)
    positions = np.array([rf.position for rf in radial_fiber_list])

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), dpi=200, constrained_layout=True)

    # cell cycle of the two populations (first 48 h, 5 fibers each)
    ax = axes[0]
    t = np.arange(1, sm.N_TIME_BINS + 1) / sm.BINS_PER_HOUR
    shown = t <= 48
    for k in np.where(types == 0)[0][:5]:
        ax.plot(t[shown], cc_history[shown, k], color=BROWN, lw=1)
    for k in np.where(types == 1)[0][:5]:
        ax.plot(t[shown], cc_history[shown, k], color=CYAN, lw=1)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Cell cycle state")
    ax.set_title("Cell cycle (brown: type 0, cyan: type 1)", fontsize=9)

    # number of SCPNs on each fiber
    ax = axes[1]
    sc = ax.scatter(positions[:, 0], positions[:, 1], c=cell_count, cmap="viridis", s=12)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"# SCPNs per fiber (ratio type1/type0 = {ratio:.2f})", fontsize=9)
    fig.colorbar(sc, ax=ax, shrink=0.8)

    # rescaled coordinates (central 120 um x 120 um)
    ax = axes[2]
    center = fiber_xy.mean(axis=0)
    half = 60
    for xy, kw in [(fiber_xy[types == 0], dict(color=BROWN, s=10)),
                   (fiber_xy[types == 1], dict(color=CYAN, s=10)),
                   (neuron_xy, dict(color="limegreen", s=25, alpha=0.7))]:
        inside = np.all(np.abs(xy - center) <= half, axis=1)
        ax.scatter(xy[inside, 0], xy[inside, 1], **kw)
    ax.set_aspect("equal")
    ax.set_xlabel("um")
    ax.set_title("Rescaled coordinates (green: SCPNs)", fontsize=9)

    # relative density
    ax = axes[3]
    centers = (sm.DISTANCE_BIN_EDGES[:-1] + sm.DISTANCE_BIN_EDGES[1:]) / 2
    ax.plot(centers, normalized_density, "o-", color="limegreen")
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Tangential distance (um)")
    ax.set_ylabel("Normalized relative density")
    ax.set_title("Relative density of SCPNs", fontsize=9)

    fig.suptitle(name)
    fs.save(fig, os.path.join(out_dir, f"example_{name}"))
    window, window_center, n_hexagon, n_windows = hexagon_window(positions, types, cell_count)
    print(f"{name}: ratio = {ratio:.3f}, 0-3 um density = {normalized_density[0]:.3f}, "
          f"hexagon windows = {n_hexagon}/{n_windows}")
    return dict(cc_history=cc_history, positions=positions, types=types, cell_count=cell_count,
                fiber_xy=fiber_xy, neuron_xy=neuron_xy, normalized_density=normalized_density,
                window=window, window_center=window_center)


WINDOW_SIZE = 17  # fibers in a window: a type-0 fiber, its 6 type-0 neighbors and the 10 type-1 fibers between


def window_fibers(positions, center):
    """Fibers in a 5-row window centered on the type-0 fiber at center (Fig. 3h, i)."""
    a = 1 / np.sqrt(3)  # distance between adjacent fibers
    d = positions - center
    return (np.abs(d[:, 0]) <= 1.6 * a) & (np.abs(d[:, 1]) <= np.sqrt(3) * a + 1e-6)


def hexagon_window(positions, types, cell_count):
    """Window shown in Fig. 3h, i.

    Among the windows centered on a type-0 fiber and lying inside the field, the one nearest to the center of the
    field in which every type-0 fiber has >=2 SCPNs and more SCPNs than every type-1 fiber. If no window qualifies
    (condition 2), the window nearest to the center is shown. Returns the mask of the fibers in the window, its
    center, and the numbers of qualifying windows and of all windows.
    """
    type0 = np.where(types == 0)[0]
    # windows ordered by distance from the center of the field; those cut by the edge are skipped
    order = np.argsort(np.sum((positions[type0] - positions.mean(axis=0)) ** 2, axis=1))
    windows = [(m, c) for c in positions[type0[order]] if (m := window_fibers(positions, c)).sum() == WINDOW_SIZE]
    hexagon = []
    for m, _ in windows:
        type0_counts, type1_counts = cell_count[m & (types == 0)], cell_count[m & (types == 1)]
        hexagon.append(type0_counts.min() >= 2 and type0_counts.min() > type1_counts.max())
    mask, center = windows[hexagon.index(True) if any(hexagon) else 0]
    return mask, center, sum(hexagon), len(windows)


def plot_fig3f_i(results, path_stem):
    """Fig. 3f-i: cell cycle state of all fibers and number of SCPNs per fiber in the center of the field."""
    fig = fs.new_figure(126, 84)
    n = len(results["condition1"]["types"])
    n_type0 = int(np.sum(results["condition1"]["types"] == 0))
    for k, (name, left, letters) in enumerate([("condition1", 9, "fh"), ("condition2", 64, "gi")]):
        r = results[name]
        # (f, g) cell cycle state; fiber 1 (type 0) at the top
        ax = fs.add_axes(fig, left, 10, 45.6, 12)
        image = ax.imshow(r["cc_history"].T, aspect="auto", cmap="pink", vmin=0, vmax=1, interpolation="nearest",
                          extent=(1 / sm.BINS_PER_HOUR, sm.TOTAL_HOURS, n + 0.5, 0.5))
        for side in ax.spines:
            ax.spines[side].set_visible(False)
        ax.set_xticks([1, sm.TOTAL_HOURS])
        ax.tick_params(length=0)
        ax.set_xlabel("(h)", labelpad=-2)
        ax.set_yticks([])
        ax.set_title(name.replace("condition", "Condition "), fontsize=10, pad=6)
        if k == 0:
            bar = fs.add_axes(fig, left - 1.4, 10, 1.2, 12)
            bar.imshow(np.array([[0], [1]]).repeat([n_type0, n - n_type0], axis=0), aspect="auto",
                       cmap=matplotlib.colors.ListedColormap([fs.RED, fs.CYAN]), interpolation="nearest")
            bar.axis("off")
            fs.figure_text(fig, left - 2, 10, "1", ha="right", va="center")
            fs.figure_text(fig, left - 2, 22, str(n), ha="right", va="center")
            fs.figure_text(fig, left - 1, 7.5, "Fiber #", ha="left", va="bottom")
        fs.panel_letter(fig, letters[0], left - 9 + 3 * k, 4)

        # (h, i) number of SCPNs per fiber
        mask, center = r["window"], r["window_center"]
        ax = fs.add_axes(fig, left, 30, 45.6, 45.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
        dots = ax.scatter(r["positions"][mask, 0], r["positions"][mask, 1], c=r["cell_count"][mask],
                          cmap=fs.PARULA, vmin=0, vmax=4, s=110, linewidths=0)
        half = 1.15
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("Tangential dim1")
        if k == 0:
            ax.set_ylabel("Tangential dim2", rotation=-90, labelpad=10)
        fs.panel_letter(fig, letters[1], left - 9 + 3 * k, 27)

    cax = fs.add_axes(fig, 112, 10, 2.2, 12)
    cbar = fig.colorbar(image, cax=cax, ticks=[0, 1])
    cbar.outline.set_visible(False)
    cax.set_title("Cell cycle\nstate", fontsize=8, linespacing=0.9)
    cax = fs.add_axes(fig, 112, 30, 2.2, 45.6)
    cbar = fig.colorbar(dots, cax=cax, ticks=range(5))
    cbar.outline.set_visible(False)
    cbar.ax.set_yticklabels(["0", "1", "2", "3", "4\u2264"])
    cax.set_title("# cell", fontsize=8)
    fs.save(fig, path_stem)


SCALE_BAR_UM = 50
MAP_WIDTH_UM, MAP_HEIGHT_UM = 112, 143


def plot_ed_fig7a_d(results, path_stem):
    """Extended Data Fig. 7a-d: rescaled coordinates and relative density of SCPNs."""
    fig = fs.new_figure(100, 106)
    mm_per_um = 38 / MAP_WIDTH_UM
    centers = (sm.DISTANCE_BIN_EDGES[:-1] + sm.DISTANCE_BIN_EDGES[1:]) / 2
    densities = [results[name]["normalized_density"] for name in CONDITIONS]
    y_low = np.floor((min(np.min(d) for d in densities) - 0.05) * 10) / 10
    y_high = np.ceil((max(np.max(d) for d in densities) + 0.05) * 10) / 10
    for k, (name, left, letters) in enumerate([("condition1", 13, "ac"), ("condition2", 55, "bd")]):
        r = results[name]
        types = r["types"]
        # (a, b) central part of the rescaled field
        ax = fs.add_axes(fig, left, 7, 38, MAP_HEIGHT_UM * mm_per_um)
        center = r["fiber_xy"].mean(axis=0)
        ax.scatter(*r["neuron_xy"].T, s=11, color=fs.SCPN_FILL, edgecolors=fs.SCPN_EDGE, linewidths=0.4, zorder=1)
        ax.scatter(*r["fiber_xy"][types == 0].T, s=3, color=fs.RED, linewidths=0, zorder=2)
        ax.scatter(*r["fiber_xy"][types == 1].T, s=3, color=fs.CYAN, linewidths=0, zorder=2)
        ax.set_xlim(center[0] - MAP_WIDTH_UM / 2, center[0] + MAP_WIDTH_UM / 2)
        ax.set_ylim(center[1] - MAP_HEIGHT_UM / 2, center[1] + MAP_HEIGHT_UM / 2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(name.replace("condition", "Condition "), fontsize=10)
        if k == 0:
            y0 = center[1] - MAP_HEIGHT_UM / 2
            x0 = center[0] - MAP_WIDTH_UM / 2 - 4
            ax.plot([x0, x0], [y0, y0 + SCALE_BAR_UM], color="black", lw=2, clip_on=False)
            ax.text(x0 - 2, y0 + SCALE_BAR_UM / 2, f"{SCALE_BAR_UM} \u00b5m", rotation=90, ha="right", va="center")
        fs.panel_letter(fig, letters[0], left - 10 + 5 * k, 0)

        # (c, d) normalized relative density
        ax = fs.add_axes(fig, left, 63, 38, 30)
        ax.plot(centers, r["normalized_density"], "-", color=fs.DENSITY_GREEN, lw=2)
        ax.set_xlim(0, sm.DISTANCE_BIN_EDGES[-1])
        ax.set_xticks([0, 10, 20, 30])
        ax.set_ylim(y_low, y_high)
        ax.set_yticks(np.arange(np.ceil(y_low * 5) / 5, y_high + 1e-9, 0.2))
        ax.yaxis.set_major_formatter("{x:.1f}")
        ax.set_xlabel("Tangential distance (\u00b5m)")
        if k == 0:
            ax.set_ylabel("Normalized\nrelative density", linespacing=0.9)
        else:
            ax.set_yticklabels([])
        fs.panel_letter(fig, letters[1], left - 10 + 5 * k, 56)
    fs.save(fig, path_stem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    parser.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    seed = sm.resolve_seed(args.seed)

    fs.apply_style()
    results = {name: run_condition(name, params, seed, args.out_dir) for name, params in CONDITIONS.items()}
    plot_fig3f_i(results, os.path.join(args.out_dir, "fig3f-i_example_conditions"))
    plot_ed_fig7a_d(results, os.path.join(args.out_dir, "ed_fig7a-d_example_conditions"))


if __name__ == "__main__":
    main()
