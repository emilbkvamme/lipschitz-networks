# IDEA: Checking the effect of adding outliers especially in the sparse regions of the training data.

# WHAT: How the networks handle outliers in the training targets of the simulated qq->Zg data, in the sparse and in the
#       dense regions of the input space. A small fraction of the training and validation events get their log10 |M|^2
#       shifted by DELTA, with a random sign. Do the networks memorize the outliers, and how much do the outliers damage
#       the predictions of the clean test events around them?
#       pT + angles inputs, l2 norm, bounds L = L_RATIO * L_data of the clean training events.
# WHY: To fit an outlier shifted by DELTA while its clean neighbour at a distance d stays right, a network must change
#      by DELTA over the distance d. A Lipschitz network changes by at most L * d there, and the clean target itself by
#      up to L_target * d, so it can fit at most a fraction m = (L + L_target) * d / DELTA of the outlier. The
#      unconstrained network can build a narrow spike and fit all of it.
#      Prediction:
#      - The Lipschitz networks memorize less of the outliers than the unconstrained one, and the less the denser the
#        data (small d). In the sparse regions (large d) the bound protects the least.
#      - What a Lipschitz network does not fit as a spike it spreads as a lower, wider bump over the clean events around
#        the outlier. The spike of the unconstrained network harms fewer test events. Which harms the test error more
#        is open.
#      - An outlier the network does not memorize keeps a large training residual, so the residuals can find it.
#      L is set from the clean L_data: with outliers, the neighbour estimate measures the outliers (about DELTA / d).

# HOW:
    # 1. Load the data, transform it to pT + angles, take log10 of the target, split 60-20-20 and standardize, as in
    #    Scaling_test.py. Only the targets get outliers, not the inputs, so the standardization and the test set are the
    #    same as in the other tests. The test targets stay clean: the networks are measured against the truth.
    # 2. The density around every training and validation event: the distance to its 10th nearest training event
    #    (standardized inputs, l2). Sparse region: the 10% of the training events with the largest distance (and the
    #    validation events beyond the same distance). Dense region: the 50% with the smallest.
    # 3. For every seed and region: outliers chosen at random, 0.1% of the events (the same number in both regions),
    #    among the training and among the validation events, log10 |M|^2 shifted by + or - DELTA (random sign). The
    #    validation events get outliers too: in practice there are no clean validation events, and the learning rate
    #    schedule and the early stopping read them. Every seed gets other outliers and another network start.
    # 4. On every training set with outliers and on the clean one: one Lipschitz network per L_RATIO and one
    #    unconstrained network. The networks trained on the clean events are the reference.
    # 5. Measures: the test MSE and MAE, how much of each outlier the networks fit (memorization), how many outliers the
    #    training residuals find (detection), and the test MAE against the distance to the nearest outlier.

# RUN (from the Scripts folder):  python Outliers.py           the full test (about 3.5 hours on the Mac)
#                                 python Outliers.py --quick   a test of a few minutes: 2 seeds, short training

# ======== IMPORTS ============#
import os
import sys
import numpy as np
import torch
from scipy.spatial import cKDTree

# The functions for the data, the training and the plots are in Simulation_utils.py (in the Simulated folder, one up)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from Simulation_utils import (DATA_PATH, plot_dir, results_dir, get_simulated_data, cartesian_to_pt_angles,
                              drop_constant_columns, split_sim_data, standardize, lipschitz_bound_estimate_of_data,
                              LipschitzModel, UnconstrainedModel, fit_many, used_slope, save_results, load_results,
                              save_figure, plt, PANEL_SIZE, C_UNCONSTRAINED)

TEST_NAME = "Outliers"          # the name of the plot and result folders of this test
INPUT_NORM = "l2"               # the norm of the network inputs, as in the l2 L scans
QUICK = "--quick" in sys.argv   # a fast test of the whole script: are there any errors before the long run?
CLEAN = "clean"                 # the name of the training set without outliers


# ======== FUNCTIONS: DATA ============#
def density_distances(X_train, X_val, n_neighbours):
    """
    Distances in the standardized inputs (l2), from the training events to the other training events:
        d_nearest:  to the nearest other training event (the d of the limit of the bound, for the memorization)
        d_density:  to the n_neighbours-th nearest other training event, large where the data is sparse
    and d_density of the validation events, also to the training events (so both are measured the same way).
    The tree only lives inside this function: it points at the training inputs, and those move to new memory when they
    are sent to the training processes.
    """
    tree = cKDTree(X_train.numpy())
    distances = tree.query(X_train.numpy(), k=n_neighbours + 1, p=2)[0] # Column 0: the event itself, at distance 0
    d_nearest = distances[:, 1].copy()
    d_density_train = distances[:, n_neighbours].copy()
    d_density_val = tree.query(X_val.numpy(), k=n_neighbours, p=2)[0][:, n_neighbours - 1].copy()
    return d_nearest, d_density_train, d_density_val


def choose_outliers(regions, region_names, n_train_outliers, n_val_outliers, seed):
    """
    For one seed and every region: the outlier events, chosen at random (without repeats) among the training and among
    the validation events of the region, each with a random sign (+1 or -1).
    The outliers do not depend on DELTA, so a scan of DELTA later shifts the same events further.
    Returns {region: dict(train=indices, train_signs=signs, val=indices, val_signs=signs)}.
    """
    rng = np.random.default_rng(seed)
    outliers = {}
    for name in region_names:
        train_candidates = np.flatnonzero(regions[name]["train"])
        val_candidates = np.flatnonzero(regions[name]["val"])
        outliers[name] = dict(
            train=rng.choice(train_candidates, size=n_train_outliers, replace=False),
            train_signs=rng.choice([-1.0, 1.0], size=n_train_outliers),
            val=rng.choice(val_candidates, size=n_val_outliers, replace=False),
            val_signs=rng.choice([-1.0, 1.0], size=n_val_outliers),
        )
    return outliers


def shifted_targets(y, indices, signs, delta):
    """A copy of the targets y (numpy, one value per event) with the events at indices shifted by signs * delta."""
    y_shifted = y.copy()
    y_shifted[indices] += signs * delta
    return y_shifted


# ======== FUNCTIONS: TRAINING ============#
def outliers_one_seed(deltas, region_names, outliers, L_arr, L_ratios, L_data_clean, train_data, val_data, test_data,
                      model_params, training_params, input_norm, seed, n_workers):
    """
    For one seed: on the clean training events and on every region and DELTA with outliers, one Lipschitz network per L
    and one unconstrained network, all trained in parallel.
    Returns one dictionary per network: the region ("clean" for the clean events), DELTA (0 for the clean events), L_ratio
    and L (None for the unconstrained network), the L_data of its training events, the losses per epoch, the test
    predictions, the trained weights, the test MSE and MAE, the largest slope it uses, and its predictions on all the
    training events (for the memorization and the detection of the outliers).
    """
    # Copies, not views: the tensors move to new memory when they are sent to the training processes
    y_train = train_data[1].numpy()[:, 0].copy()
    y_val = val_data[1].numpy()[:, 0].copy()

    # The training sets: the clean one first, then one per region and DELTA
    training_sets = [dict(region=CLEAN, delta=0.0, y_train=train_data[1], y_val=val_data[1], L_data_train=L_data_clean)]
    for name in region_names:
        for delta in deltas:
            out = outliers[name]
            y_train_shifted = shifted_targets(y_train, out["train"], out["train_signs"], delta)
            y_val_shifted = shifted_targets(y_val, out["val"], out["val_signs"], delta)
            y_train_shifted = torch.from_numpy(y_train_shifted).reshape(-1, 1)
            y_val_shifted = torch.from_numpy(y_val_shifted).reshape(-1, 1)
            # What the neighbour estimate gives with the outliers: not used for the bounds, only printed
            L_data_train = lipschitz_bound_estimate_of_data(train_data[0], y_train_shifted, norm=2)
            print(f"Seed {seed}, {name} region, DELTA = {delta:g}: L_data with the outliers = {L_data_train:.3f} "
                  f"(clean: {L_data_clean:.3f})")
            training_sets.append(dict(region=name, delta=delta, y_train=y_train_shifted, y_val=y_val_shifted,
                                      L_data_train=L_data_train))

    jobs = []
    infos = [] # What each job is: the training set and the bound
    for training_set in training_sets:
        fit_settings = dict(trn_data=(train_data[0], training_set["y_train"]),
                            val_data=(val_data[0], training_set["y_val"]), test_data=test_data, seed=seed,
                            **training_params)
        # The output starts at the mean of the training targets, outliers included: the only mean one would have
        set_model_params = dict(**model_params, output_bias_init=float(training_set["y_train"].mean()))
        info = dict(region=training_set["region"], delta=training_set["delta"],
                    L_data_train=training_set["L_data_train"])

        for L, L_ratio in zip(L_arr, L_ratios):
            lipschitz_kwargs = dict(**set_model_params, lipschitz_bound=float(L), input_norm=input_norm)
            jobs.append(dict(model_cls=LipschitzModel, model_kwargs=lipschitz_kwargs, **fit_settings))
            infos.append(dict(**info, L_ratio=L_ratio, L=float(L)))
        jobs.append(dict(model_cls=UnconstrainedModel, model_kwargs=set_model_params, **fit_settings))
        infos.append(dict(**info, L_ratio=None, L=None))

    print(f"Seed {seed}: training {len(jobs)} networks")
    results = fit_many(jobs, n_workers=n_workers)

    y_test = test_data[1].numpy()[:, 0] # Made after the training, so it points at the memory the tensor has now
    for job, info, result in zip(jobs, infos, results):
        result.update(info)
        model = job["model_cls"](**job["model_kwargs"]) # The trained network, rebuilt from its weights
        model.load_state_dict(result["state_dict"])

        errors = y_test - result["predictions"][:, 0] # Truth - prediction, log10 |M|^2, clean test targets
        result["MSE"] = float(np.mean(errors**2))
        result["MAE"] = float(np.mean(np.abs(errors)))
        result["max_slope"], result["slope_999"] = used_slope(model, test_data[0], input_norm)
        with torch.no_grad():
            result["train_predictions"] = model(train_data[0]).numpy()[:, 0]
    return results


def print_outlier_summary(results, num_epochs):
    """One line per network: the training set, the test errors, the largest slope it uses, and how the training went."""
    print(f"{'region':>7} {'DELTA':>6} {'L/L_data':>8} {'MSE':>10} {'MAE':>8} {'slope':>7} {'epochs':>7} {'best':>5}")
    for result in results:
        name = "none" if result["L_ratio"] is None else f"{result['L_ratio']:g}"
        val_losses = np.array(result["val_losses"])
        best = int(np.argmin(val_losses)) + 1
        # train() only goes back to the best weights when early stopping ends the training
        cap = "  hit the cap: last weights, not the best" if len(val_losses) == num_epochs else ""
        print(f"{result['region']:>7} {result['delta']:6g} {name:>8} {result['MSE']:10.3e} {result['MAE']:8.4f} "
              f"{result['max_slope']:7.3f} {len(val_losses):7d} {best:5d}{cap}")


# ======== FUNCTIONS: MEASURES ============#
def find_network(results, region, delta, L_ratio):
    """The network of one seed trained on one training set (region and DELTA), with bound L_ratio (None: unconstrained)."""
    for result in results:
        if result["region"] == region and result["delta"] == delta and result["L_ratio"] == L_ratio:
            return result


def memorization(train_predictions, y_clean, indices, signs, delta):
    """
    How much of each outlier a network fits: (prediction - clean target) / shift, at the outlier events.
    0: the network ignores the outlier and predicts the clean target. 1: it fits the shifted target exactly.
    For a network trained on the clean events it is its own error divided by the shift: the level of "not memorized".
    """
    return (train_predictions[indices] - y_clean[indices]) / (signs * delta)


def detection_efficiency(train_predictions, y_shifted, indices, false_alarm_rate):
    """
    The fraction of the outliers the training residuals find: the outliers whose residual |target - prediction| (with the
    targets one has, outliers included) is larger than that of all but false_alarm_rate of the other training events.
    """
    residual = np.abs(y_shifted - train_predictions)
    is_outlier = np.zeros(len(residual), dtype=bool)
    is_outlier[indices] = True
    threshold = np.percentile(residual[~is_outlier], 100 * (1 - false_alarm_rate))
    return float(np.mean(residual[is_outlier] > threshold))


def print_final_table(all_results, all_outliers, region_names, deltas, L_ratios, y_train, false_alarm_rate):
    """
    For every region and DELTA, the mean over the seeds of: the test MSE of the networks trained with the outliers, and
    its ratio to the network of the same kind trained on the clean events; the mean memorization of the outliers; the
    fraction of the outliers the training residuals find. The clean networks are shown next to it ("clean" columns):
    they never saw the outliers, so they give the level of no memorization and of the best detection.
    """
    networks = list(L_ratios) + [None]
    for name in region_names:
        for delta in deltas:
            L_data_train = []
            for results in all_results:
                L_data_train.append(find_network(results, name, delta, None)["L_data_train"])
            print(f"\n{name} region, DELTA = {delta:g}, mean over {len(all_results)} seeds. L_data with the outliers = "
                  f"{np.mean(L_data_train):.3f}")
            print(f"{'network':>14} {'MSE':>10} {'/ clean':>8} {'memorized':>10} {'clean':>7} "
                  f"{'found':>6} {'clean':>6}")
            for L_ratio in networks:
                label = "unconstrained" if L_ratio is None else f"{L_ratio:g} L_data"
                mse, mse_clean, memorized, memorized_clean, found, found_clean = [], [], [], [], [], []
                for results, outliers in zip(all_results, all_outliers):
                    out = outliers[name]
                    network = find_network(results, name, delta, L_ratio)
                    clean = find_network(results, CLEAN, 0.0, L_ratio)
                    y_shifted = shifted_targets(y_train, out["train"], out["train_signs"], delta)
                    mse.append(network["MSE"])
                    mse_clean.append(clean["MSE"])
                    memorized.append(np.mean(memorization(network["train_predictions"], y_train, out["train"],
                                                          out["train_signs"], delta)))
                    memorized_clean.append(np.mean(memorization(clean["train_predictions"], y_train, out["train"],
                                                                out["train_signs"], delta)))
                    found.append(detection_efficiency(network["train_predictions"], y_shifted, out["train"],
                                                      false_alarm_rate))
                    found_clean.append(detection_efficiency(clean["train_predictions"], y_shifted, out["train"],
                                                            false_alarm_rate))
                print(f"{label:>14} {np.mean(mse):10.3e} {np.mean(mse) / np.mean(mse_clean):8.2f} "
                      f"{np.mean(memorized):10.3f} {np.mean(memorized_clean):7.3f} {np.mean(found):6.2f} "
                      f"{np.mean(found_clean):6.2f}")


# ======== FUNCTIONS: PLOTS ============#
def binned_mean(values, x, edges, min_events):
    """The mean of values in every bin of x. nan for the bins with fewer than min_events events: too few for a mean."""
    row = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (x >= lo) & (x < hi)
        if in_bin.sum() >= min_events:
            row.append(values[in_bin].mean())
        else:
            row.append(np.nan)
    return row


def plot_errorbars(ax, x, values, color, label):
    """
    The mean over the seeds (one row per seed), with the lowest and highest seed as error bar. A bin with too few events
    in one seed (nan) is left out of that bin's mean; a bin without a value in any seed is not drawn.
    """
    has_value = ~np.all(np.isnan(values), axis=0)
    x = np.asarray(x)[has_value]
    values = values[:, has_value]
    mean = np.nanmean(values, axis=0)
    error = [mean - np.nanmin(values, axis=0), np.nanmax(values, axis=0) - mean]
    ax.errorbar(x, mean, yerr=error, fmt="o-", color=color, label=label)


def plot_mean_line(ax, x, values, color, ls):
    # The mean over the seeds as a plain line, without the bins that have no value in any seed
    has_value = ~np.all(np.isnan(values), axis=0)
    ax.plot(np.asarray(x)[has_value], np.nanmean(values[:, has_value], axis=0), color=color, ls=ls)


def plain_log_ticks(axis):
    # Ticks at 1, 2 and 5 times the powers of 10, written as plain numbers (0.2, 0.5, 1): the distances span only one or
    # two decades, too few for labels at the powers of 10 alone
    axis.set_major_locator(plt.LogLocator(subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(plt.FormatStrFormatter("%g"))
    axis.set_minor_formatter(plt.NullFormatter())


def finish_two_panel_plot(fig, ax, n_plain, plot_dir, file_name):
    # Matplotlib lists the plain lines (dashed, dotted) before the error bars: put the networks first in the legend
    handles, labels = ax.get_legend_handles_labels()
    handles = handles[n_plain:] + handles[:n_plain]
    labels = labels[n_plain:] + labels[:n_plain]
    # Below the figure: the lines fill the top panel
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    save_figure(fig, plot_dir, file_name)


def plot_memorization(all_results, all_outliers, name, delta, L_ratios, L_arr, L_data_clean, y_train, d_nearest,
                      plot_dir, file_name, n_bins=8, min_events=10):
    """
    Top panel: how much of the outliers the networks fit (memorization, see memorization) against the distance from the
    outlier to its nearest training event, the d that limits a Lipschitz network. Solid: the networks trained with the
    outliers, the mean over the seeds with the lowest and highest seed as error bar. Dashed, in the same colours: the
    networks trained on the clean events, on the same events (their level of "not memorized").
    Dotted: the most a network with bound L can fit, (L + L_target) d / DELTA, with L_target estimated by the clean
    L_data. It leaves out the error of the network at the neighbour, small next to DELTA.
    Bottom panel: the number of outliers in every bin, of all seeds together.
    """
    # Bins of the distance, the same for every seed, from the outliers of all seeds together
    all_distances = []
    for outliers in all_outliers:
        all_distances.extend(d_nearest[outliers[name]["train"]])
    all_distances = np.array(all_distances)
    edges = np.geomspace(np.percentile(all_distances, 1), np.percentile(all_distances, 99), n_bins + 1)
    centres = np.sqrt(edges[:-1] * edges[1:]) # The middle of a logarithmic bin

    shades = plt.cm.Oranges(np.linspace(0.5, 0.9, len(L_ratios)))
    colors = list(shades) + [C_UNCONSTRAINED]
    labels = []
    for L_ratio in L_ratios:
        labels.append(f"{L_ratio:g}" + r" $L_\mathrm{data}$")
    labels.append("Unconstrained")
    networks = list(L_ratios) + [None]

    fig, (ax, ax_hist) = plt.subplots(2, 1, figsize=(PANEL_SIZE[0], 1.5 * PANEL_SIZE[1]), sharex=True,
                                      gridspec_kw=dict(height_ratios=[2, 1], hspace=0.08))
    ax.axhline(0, color="black", lw=0.8) # Nothing of the outlier fitted
    ax.axhline(1, color="black", lw=0.8) # The outlier fitted exactly
    for L_ratio, color, label in zip(networks, colors, labels):
        values = []
        values_clean = []
        for results, outliers in zip(all_results, all_outliers):
            out = outliers[name]
            network = find_network(results, name, delta, L_ratio)
            clean = find_network(results, CLEAN, 0.0, L_ratio)
            m = memorization(network["train_predictions"], y_train, out["train"], out["train_signs"], delta)
            m_clean = memorization(clean["train_predictions"], y_train, out["train"], out["train_signs"], delta)
            values.append(binned_mean(m, d_nearest[out["train"]], edges, min_events))
            values_clean.append(binned_mean(m_clean, d_nearest[out["train"]], edges, min_events))
        plot_errorbars(ax, centres, np.array(values), color, label)
        plot_mean_line(ax, centres, np.array(values_clean), color, "--")
    ax.plot([], [], color="black", ls="--", label="Trained without outliers") # One legend entry for the dashed lines

    d = np.geomspace(edges[0], edges[-1], 50)
    for L, color in zip(L_arr, shades):
        ax.plot(d, (L + L_data_clean) * d / delta, color=color, ls=":")
    ax.plot([], [], color="black", ls=":", label="Limit of the bound")
    # The fraction runs from 0 to 1; the limit of the bound grows above 1 at large distances, where it no longer limits
    ax.set_ylim(-0.25, 1.25)
    ax.set_ylabel("Fraction fitted")
    ax.set_title(f"{name.capitalize()} region, " + r"$\Delta$" + f" = {delta:g}")

    ax_hist.hist(all_distances, bins=edges, histtype="step", color="black") # Linear: the counts span only a factor 10
    ax_hist.set_xscale("log")
    plain_log_ticks(ax_hist.xaxis)
    ax_hist.set_xlabel("Distance to the nearest training event")
    ax_hist.set_ylabel("Outliers")
    finish_two_panel_plot(fig, ax, 2, plot_dir, file_name)


def plot_mae_vs_outlier_distance(all_results, all_outliers, name, delta, L_ratios, X_train, X_test, y_test, plot_dir,
                                 file_name, n_bins=15, min_events=20):
    """
    Top panel: the MAE of the clean test events against their distance to the nearest outlier (standardized inputs,
    l2), how far the damage of the outliers reaches. Solid: the networks trained with the outliers, the mean over the
    seeds with the lowest and highest seed as error bar. Dashed, in the same colours: the networks trained on the clean
    events, in the same bins (their MAE without outliers). Every seed has its own outliers, so its own distances.
    Bottom panel: the number of test events in every bin, for the outliers of the first seed.
    """
    # The distance of every test event to the nearest outlier, per seed
    distances = []
    for outliers in all_outliers:
        tree = cKDTree(X_train[outliers[name]["train"]]) # Only the outlier events
        distances.append(tree.query(X_test, k=1, p=2)[0])
    edges = np.geomspace(np.percentile(distances[0], 0.5), np.percentile(distances[0], 99.9), n_bins + 1)
    centres = np.sqrt(edges[:-1] * edges[1:])

    shades = plt.cm.Oranges(np.linspace(0.5, 0.9, len(L_ratios)))
    colors = list(shades) + [C_UNCONSTRAINED]
    labels = []
    for L_ratio in L_ratios:
        labels.append(f"{L_ratio:g}" + r" $L_\mathrm{data}$")
    labels.append("Unconstrained")
    networks = list(L_ratios) + [None]

    fig, (ax, ax_hist) = plt.subplots(2, 1, figsize=(PANEL_SIZE[0], 1.5 * PANEL_SIZE[1]), sharex=True,
                                      gridspec_kw=dict(height_ratios=[2, 1], hspace=0.08))
    for L_ratio, color, label in zip(networks, colors, labels):
        values = []
        values_clean = []
        for results, distance in zip(all_results, distances):
            network = find_network(results, name, delta, L_ratio)
            clean = find_network(results, CLEAN, 0.0, L_ratio)
            values.append(binned_mean(np.abs(y_test - network["predictions"][:, 0]), distance, edges, min_events))
            values_clean.append(binned_mean(np.abs(y_test - clean["predictions"][:, 0]), distance, edges, min_events))
        plot_errorbars(ax, centres, np.array(values), color, label)
        plot_mean_line(ax, centres, np.array(values_clean), color, "--")
    ax.plot([], [], color="black", ls="--", label="Trained without outliers")
    ax.set_yscale("log")
    ax.set_ylabel("Test MAE")
    ax.set_title(f"{name.capitalize()} region, " + r"$\Delta$" + f" = {delta:g}")

    ax_hist.hist(distances[0], bins=edges, histtype="step", color="black")
    ax_hist.set_xscale("log")
    plain_log_ticks(ax_hist.xaxis)
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("Distance to the nearest outlier")
    ax_hist.set_ylabel("Test events")
    finish_two_panel_plot(fig, ax, 1, plot_dir, file_name)


def main():
    # DEFINING PATHS AND PARAMETERS
    DELTAS = [1.0] # The shift of the outliers in log10 |M|^2: 1 is a factor 10 in |M|^2. A list, for a scan later
    REGION_NAMES = ["sparse", "dense"]
    N_NEIGHBOURS = 10 # The density of an event: the distance to its 10th nearest training event
    SPARSE_PERCENTILE = 90 # Sparse region: the 10% of the training events with the largest distance
    DENSE_PERCENTILE = 50 # Dense region: the 50% with the smallest
    OUTLIER_FRACTION = 0.001 # Outliers per region: 0.1% of the training (and validation) events, 454 training events
    FALSE_ALARM_RATE = 0.001 # The detection may flag 0.1% of the clean training events as outliers
    SEEDS = [0, 1, 2, 3, 4] # Other outliers and another network start for every seed
    # The bounds, as multiples of the L_data of the CLEAN training events. As in Scaling_test: at 1 L_data the bound
    # limits the network, at 2 L_data it no longer does on clean events
    L_RATIOS = [1.0, 2.0]
    N_WORKERS = 6 # Networks trained at the same time: the Mac has 6 fast cores

    # The same training settings as the other tests: all training events, so no conversion of the epochs is needed
    LR = 3e-3 # The learning rate at the start
    LR_PATIENCE = 5 # Halve the learning rate when the validation loss has not improved for more than this long
    BATCH_SIZE = 1024
    NUM_EPOCHS = 200 # The cap: 200 * 445 = 89000 gradient steps for every network
    MAX_ITER = 20 # Early stopping patience: stop when the validation loss has not improved for this long
    DEPTH = 3
    HIDDEN_DIM = 64

    if QUICK:
        SEEDS = [0, 1] # Two, so the spread between the seeds is tested too
        NUM_EPOCHS = 2
        MAX_ITER = 2
        LR_PATIENCE = 1
    ending = "_quick" if QUICK else "" # The quick run gets its own result and plot files
    PLOT_DIR = plot_dir(TEST_NAME)

    # LOAD SIMULATION DATA: the 16 Cartesian momentum columns, and |M|^2
    data, target = get_simulated_data(DATA_PATH)

    # TRANSFORMATION OF DATA, as in Scaling_test.py
    log_target = np.log10(target)
    data = cartesian_to_pt_angles(data) # 16 -> 10 input variables
    data = drop_constant_columns(data)

    # TRAIN-VALIDATION-TEST SPLIT of all events, then standardized inputs (with the training events)
    train_data, val_data, test_data = split_sim_data(data, log_target)
    train_data, val_data, test_data = standardize(train_data, val_data, test_data)

    # L OF THE CLEAN TRAINING EVENTS: sets the bounds of all networks, with and without outliers
    L_data_clean = lipschitz_bound_estimate_of_data(train_data[0], train_data[1], norm=2)
    L_arr = np.array(L_RATIOS) * L_data_clean
    print(f"L_data of the clean training events = {L_data_clean:.3f} (l2), bounds L = {np.round(L_arr, 3)}")

    # THE SPARSE AND THE DENSE REGION, from the distance to the 10th nearest training event
    d_nearest, d_density_train, d_density_val = density_distances(train_data[0], val_data[0], N_NEIGHBOURS)
    sparse_limit = np.percentile(d_density_train, SPARSE_PERCENTILE)
    dense_limit = np.percentile(d_density_train, DENSE_PERCENTILE)
    regions = dict(
        sparse=dict(train=d_density_train > sparse_limit, val=d_density_val > sparse_limit),
        dense=dict(train=d_density_train < dense_limit, val=d_density_val < dense_limit),
    )
    n_train_outliers = int(OUTLIER_FRACTION * len(train_data[0]))
    n_val_outliers = int(OUTLIER_FRACTION * len(val_data[0]))
    for name in REGION_NAMES:
        print(f"{name} region: {regions[name]['train'].sum()} training and {regions[name]['val'].sum()} validation "
              f"events, {n_train_outliers} and {n_val_outliers} of them get outliers")
    print(f"Distance to the {N_NEIGHBOURS}th neighbour: sparse above {sparse_limit:.3f}, dense below {dense_limit:.3f}")

    # TRAINING AND EVALUATION OF NETWORKS
    # output_bias_init is not here: it is the mean of the training targets of each training set, set in outliers_one_seed
    model_params = dict(input_dim=data.shape[1], hidden_dim=HIDDEN_DIM, output_dim=1, depth=DEPTH)
    training_params = dict(lr=LR, lr_patience=LR_PATIENCE, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE,
                           max_iter=MAX_ITER)

    # One file per seed, saved as soon as the seed is done (Results/Outliers/outliers_seed<seed>.pkl), with the
    # outlier events of that seed. A seed that is already saved with the same settings is loaded instead of trained again
    settings = dict(deltas=DELTAS, region_names=REGION_NAMES, n_neighbours=N_NEIGHBOURS,
                    sparse_percentile=SPARSE_PERCENTILE, dense_percentile=DENSE_PERCENTILE,
                    outlier_fraction=OUTLIER_FRACTION, L_arr=[float(L) for L in L_arr], model_params=model_params,
                    training_params=training_params, input_norm=INPUT_NORM)
    all_results = [] # One list of networks per seed
    all_outliers = [] # The outlier events of every seed
    for seed in SEEDS:
        file_name = os.path.join(results_dir(TEST_NAME), f"outliers{ending}_seed{seed}.pkl")
        saved = None
        if os.path.exists(file_name):
            saved = load_results(file_name)
        if saved is not None and saved["settings"] == settings:
            print(f"Seed {seed} is already done: {file_name}")
            results = saved["results"]
            outliers = saved["outliers"]
        else:
            outliers = choose_outliers(regions, REGION_NAMES, n_train_outliers, n_val_outliers, seed)
            results = outliers_one_seed(DELTAS, REGION_NAMES, outliers, L_arr, L_RATIOS, L_data_clean, train_data,
                                        val_data, test_data, model_params, training_params, INPUT_NORM, seed,
                                        N_WORKERS)
            save_results(dict(settings=settings, results=results, outliers=outliers), file_name)
        print_outlier_summary(results, NUM_EPOCHS)
        all_results.append(results)
        all_outliers.append(outliers)

    # MEASURES AND PLOTS. Made after the training: the tensors have moved to new memory by now
    y_train = train_data[1].numpy()[:, 0].copy() # The clean training targets
    y_test = test_data[1].numpy()[:, 0].copy()
    X_train = train_data[0].numpy().copy()
    X_test = test_data[0].numpy().copy()
    print_final_table(all_results, all_outliers, REGION_NAMES, DELTAS, L_RATIOS, y_train, FALSE_ALARM_RATE)

    for name in REGION_NAMES:
        for delta in DELTAS:
            plot_memorization(all_results, all_outliers, name, delta, L_RATIOS, L_arr, L_data_clean, y_train,
                              d_nearest, PLOT_DIR, f"memorization_{name}_delta{delta:g}{ending}.pdf")
            plot_mae_vs_outlier_distance(all_results, all_outliers, name, delta, L_RATIOS, X_train, X_test, y_test,
                                         PLOT_DIR, f"mae_vs_outlier_distance_{name}_delta{delta:g}{ending}.pdf")
    return

# The networks are trained in parallel processes, which on macOS start a fresh Python that imports this file.
# The guard makes sure only the original process runs main().
if __name__ == "__main__":
    main()
