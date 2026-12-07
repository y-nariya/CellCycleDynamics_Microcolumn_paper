# extended Data Fig. 6a-d: flat generation probability

import argparse
import itertools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import figure_style as fs
import simulation_model as sm

HERE = os.path.dirname(os.path.abspath(__file__))
N_TIME_BINS = sm.N_TIME_BINS
DURATION = sm.GENERATION_DURATION_BINS


def build_flat_prob(prob, duration_bins):
    return np.concatenate([np.full(duration_bins, prob), np.zeros(N_TIME_BINS - duration_bins)])


HALFNORMAL = sm.build_cell_generation_prob(DURATION)
MATCHED_PROB = HALFNORMAL.sum() / DURATION  # keeps the expected total number of generation events

# The order defines the random seeds; keep it unchanged for reproducibility.
GENERATION_CONDITIONS = {
    "halfnormal_34h": HALFNORMAL,
    "flat_matched_34h": build_flat_prob(MATCHED_PROB, DURATION),
    "flat_p1_34h": build_flat_prob(1.0, DURATION),
}
GRID_ORDER = ["cyclerandomness", "cycle_diff", "trapeffectiveheight",
              "tangentialmigrationcellcycle", "tangentialmigrationprob", "IPratio"]


def seed_entropy(base_seed, cond_index, seed_index, param_index):
    if base_seed == 0:
        return [cond_index, seed_index, param_index]
    return [base_seed, cond_index, seed_index, param_index]


def run_one(task):
    generation_name, seed_index, base_seed, entropy, params = task
    seed = int(np.random.SeedSequence(entropy).generate_state(1)[0])
    np.random.seed(seed)
    radial_fiber_list = sm.define_radial_fibers(params["cyclerandomness"], params["cycle_diff"],
                                                rng=np.random.default_rng(seed))
    cell_count, _ = sm.simulation(
        radial_fiber_list,
        params["trapeffectiveheight"],
        params["tangentialmigrationcellcycle"],
        params["tangentialmigrationprob"],
        params["IPratio"],
        cell_generation_prob=GENERATION_CONDITIONS[generation_name],
    )
    types = np.array([rf.type for rf in radial_fiber_list])
    return {
        "generation": generation_name,
        "seed_index": seed_index,
        "base_seed": base_seed,
        **params,
        "n_neurons": int(cell_count.sum()),
        "celltype_ratio": sm.celltype_ratio(cell_count, types),
    }


def bias(ratio):
    ratio = np.asarray(ratio, dtype=float)
    return np.maximum(ratio, 1 / ratio)


HIST_BINS = np.arange(1, 13, 1.0)  # same as Fig. 3e
HIST_INSET_MIN = 3
# (generation condition, letters of the probability and histogram panels, left of the column in mm)
PAPER_PANELS = [("flat_matched_34h", "a", "b", 0), ("flat_p1_34h", "c", "d", 82)]


def plot_summary(df, path_stem):
    """Extended Data Fig. 6a-d. Bars: mean over repetitions."""
    fig = fs.new_figure(183, 100)
    time_axis = np.arange(N_TIME_BINS) / sm.BINS_PER_HOUR
    centers = (HIST_BINS[:-1] + HIST_BINS[1:]) / 2
    tail = centers >= HIST_INSET_MIN
    hist = {}
    for name, *_ in PAPER_PANELS:
        sub = df[df["generation"] == name]
        hist[name] = np.array([np.histogram(bias(sub[sub["seed_index"] == s]["celltype_ratio"]), bins=HIST_BINS)[0]
                               for s in sorted(sub["seed_index"].unique())]).mean(axis=0)
    # same y axis for the insets of b and d
    inset_top = max(5.0, np.ceil(max(h[tail].max() for h in hist.values()) / 5) * 5)
    for name, letter_prob, letter_hist, left in PAPER_PANELS:
        ax = fs.add_axes(fig, left + 13.5, 13, 50, 12.5)
        ax.plot(time_axis, HALFNORMAL, ":", color=fs.LIGHT_GRAY, lw=2)
        ax.plot(time_axis, GENERATION_CONDITIONS[name], "-", color=fs.ORANGE, lw=2, clip_on=False)
        fs.arrow_time_axis(ax, sm.TOTAL_HOURS)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 1])
        ax.tick_params(axis="y", direction="in")
        if left == 0:
            ax.set_ylabel("Proportion of\ncell generation", linespacing=0.9)
        fs.panel_letter(fig, letter_prob, left, 2)

        counts = hist[name]
        ax = fs.add_axes(fig, left + 14, 35, 67, 53)
        ax.bar(centers, counts, width=1.0, color=fs.PURPLE)
        ax.set_xlim(0, 12)
        ax.set_xticks(range(0, 13, 2))
        ax.set_ylim(0, 2304)
        ax.set_yticks(range(0, 2001, 500))
        ax.set_xlabel("Ratio of # neurons in the two kinds of fibers")
        if left == 0:
            ax.set_ylabel("Frequency")
        else:
            ax.annotate("", xy=(4.6, 0.1), xytext=(3.4, 0.1), xycoords=("data", "axes fraction"),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.12", lw=0.6, color="black"))
            ax.text(4.7, 0.1, "Biased allocation", transform=ax.get_xaxis_transform(), va="center")
        inset = ax.inset_axes([0.45, 0.42, 0.52, 0.52])
        inset.bar(centers[tail], counts[tail], width=1.0, color=fs.PURPLE)
        inset.set_xlim(HIST_INSET_MIN, 12)
        inset.set_xticks(range(4, 13, 2))
        inset.set_ylim(0, inset_top)
        inset.set_yticks(np.arange(0, inset_top + 1, 5))
        inset.tick_params(labelsize=6)
        for side in ("top", "right"):
            inset.spines[side].set_visible(True)
        fs.zoom_lines(ax, inset, HIST_INSET_MIN, 12)
        fs.panel_letter(fig, letter_hist, left, 31)
    fs.save(fig, path_stem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5, help="number of independent repetitions")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=0, help="base random seed")
    parser.add_argument("--random-seed", action="store_true", help="use a random base seed")
    parser.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fs.apply_style()
    print(f"matched flat probability: {MATCHED_PROB:.4f}")
    base_seed = sm.resolve_seed(None if args.random_seed else args.seed)

    param_list = [dict(zip(GRID_ORDER, values))
                  for values in itertools.product(*[sm.PARAMETER_GRID[k] for k in GRID_ORDER])]
    tasks = []
    for cond_index, name in enumerate(GENERATION_CONDITIONS):
        for seed_index in range(args.seeds):
            for param_index, params in enumerate(param_list):
                tasks.append((name, seed_index, base_seed,
                              seed_entropy(base_seed, cond_index, seed_index, param_index), params))

    with Pool(args.workers) as pool:
        records = list(pool.imap_unordered(run_one, tasks, chunksize=16))

    df = pd.DataFrame(records)
    csv_path = os.path.join(args.out_dir, "ed_fig6a-d_flat_generation.csv")
    df.to_csv(csv_path, index=False)
    plot_summary(df, os.path.join(args.out_dir, "ed_fig6a-d_flat_generation"))
    print("saved", csv_path)


if __name__ == "__main__":
    main()
