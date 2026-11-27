# WHAT: How the networks predict |M|^2 of events in a region of phase space they were not trained on, on the simulated
#       qq->Zg data: extrapolation beyond the edge of the training events, and interpolation across a gap in them.
#       pT + angles inputs, l2 norm, bounds L = L_RATIO * L_data of the seen training events.
# WHY: Inside the training events the networks are pinned by the data. Outside them only the architecture decides what
#      the network does. Both networks are piecewise linear (GroupSort and ReLU), so far from the training events both
#      continue in straight lines. The bound limits the slope of those lines: the prediction of a Lipschitz network
#      changes at most by L * d at a distance d from the nearest training event. The unconstrained network has no limit.
#      Does the bound make the extrapolation better (no wild lines) or worse (too flat to follow a steep target)?
#      Prediction: beyond the edge in |y*| the target keeps rising toward the collinear pole. If L is below the slope the
#      target needs there, the Lipschitz network predicts too low, more so the further from the edge. The unconstrained
#      network can follow the slope or overshoot, and its seeds disagree more. In the gap both should do well.
#      Added after the first run: a Lipschitz network with a bound of 10 L_data, far above any slope the networks use
#      (about 1.2 L_data). It has the architecture of the Lipschitz networks (normalized weights, GroupSort) without a
#      bound that limits it. If it extrapolates like the 2 L_data network, the architecture decides how the networks
#      extrapolate; if it extrapolates like the unconstrained network, the bound does.

# HOW:
    # 1. Load the data, transform it to pT + angles, take log10 of the target and split 60-20-20, as in Scaling_test.py.
    #    The split has a fixed seed, so the test set is the same as in the other tests.
    # 2. Every region is a cut on a variable computed from the inputs, never on the target (that would select on the
    #    answer). The unseen part is a band of percentiles of that variable over the training events, 20% of the events
    #    in every region, so every network trains on the same number of events:
    #       y_star_extrapolation: unseen |y*| above its 80th percentile (the target rises there)
    #       pT_extrapolation:     unseen pT_g above its 80th percentile (the target falls there)
    #       y_star_interpolation: unseen |y*| between its 50th and 70th percentile (a gap)
    #       all_seen:             no cut, the reference: what the networks reach when they have seen every region
    # 3. Training and validation events: only the seen ones. Test events: all of them, marked as seen or unseen. The inputs
    #    are standardized with the seen training events and L_data is estimated on them: nothing of the unseen region is
    #    used. On every region one Lipschitz network per L_RATIO and one unconstrained network, all with the same number
    #    of gradient steps as the networks of the other tests (200 epochs of all training events).
    # 4. Plots per region: the mean error, the MAE and the spread between the seeds against the cut variable (the unseen
    #    band shaded), and the MAE against the distance to the nearest seen training event, with the limit the bound
    #    sets. The networks trained on all events (all_seen) are shown dashed in every plot.

# RUN (from the Scripts folder):  python Extrapolation_test.py           the full test (about 5 hours on the Mac; only
#                                                                        the networks not saved yet are trained)
#                                 python Extrapolation_test.py --quick   a test of about 10 minutes: 2 seeds, short training

# ======== IMPORTS ============#
import os
import sys
import math
import numpy as np
import torch
from scipy.spatial import cKDTree

# The functions for the data, the training and the plots are in Simulation_utils.py (in the Simulated folder, one up)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from Simulation_utils import (DATA_PATH, plot_dir, results_dir, get_simulated_data, cartesian_to_pt_angles,
                              drop_constant_columns, split_sim_data, lipschitz_bound_estimate_of_data,
                              LipschitzModel, UnconstrainedModel, fit_many, used_slope, save_results, load_results,
                              save_figure, plt, PANEL_SIZE, C_UNCONSTRAINED)

TEST_NAME = "Extrapolation_test"  # the name of the plot and result folders of this test
INPUT_NORM = "l2"                 # the norm of the network inputs, as in the l2 L scans
QUICK = "--quick" in sys.argv     # a fast test of the whole script: are there any errors before the long run?
REFERENCE = "all_seen"            # the name of the region without a cut

# How the cut variables are written on the plots
VARIABLES = {
    "abs_y_star": dict(label=r"$|y^*|$", unit=""),
    "pT_g": dict(label=r"$p_{T,g}$", unit="GeV"),
}


# ======== FUNCTIONS: DATA ============#
def epochs_for_same_steps(epochs_of_all_events, n_train_all, n_train, batch_size):
    """
    The number of epochs on n_train events that gives as many gradient steps as epochs_of_all_events epochs on all
    n_train_all training events (the same as in Scaling_test.py). A region trains on 80% of the events, so it needs
    25% more epochs for the same number of steps.
    """
    steps_per_epoch_all = math.ceil(n_train_all / batch_size)
    steps_per_epoch = math.ceil(n_train / batch_size)
    return math.ceil(epochs_of_all_events * steps_per_epoch_all / steps_per_epoch)


def cut_variable(X_raw, variable):
    """
    The variable a region cuts on, for every event, from the raw (not standardized) pT + angles inputs, whose columns
    are E_1, E_2, E_Z, pT_Z, phi_Z, y_Z, E_g, pT_g, phi_g, y_g.
        "abs_y_star": |y*|, the rapidity of the gluon in the rest frame of the two incoming partons,
                      y* = y_g - 0.5 ln(E_1 / E_2). log10 |M|^2 rises with |y*| toward the collinear pole.
        "pT_g":       the transverse momentum of the gluon. log10 |M|^2 falls with it.
    """
    X = X_raw.numpy()
    if variable == "abs_y_star":
        E1, E2, y_g = X[:, 0], X[:, 1], X[:, 9]
        return np.abs(y_g - 0.5 * np.log(E1 / E2))
    if variable == "pT_g":
        return X[:, 7].copy() # A copy, not a view of the tensor (see y_true in main)
    raise ValueError(f"Unknown cut variable: {variable}")


def unseen_limits(z_train, unseen_percentiles):
    """
    The limits (low, high) of the unseen band: the given percentiles of the cut variable over all training events.
    Percentiles, not fixed values, so every region leaves out the same fraction of the events.
    The 100th percentile becomes infinity, so the test events beyond the largest training value are unseen too.
    """
    low = float(np.percentile(z_train, unseen_percentiles[0]))
    if unseen_percentiles[1] == 100:
        high = np.inf
    else:
        high = float(np.percentile(z_train, unseen_percentiles[1]))
    return low, high


def is_unseen(z, low, high):
    return (z > low) & (z < high)


def prepare_region(region, train_raw, val_raw, test_raw):
    """
    The data of one region: the seen training and validation events and all test events, standardized with the mean and
    std of the seen training events, and which test events are unseen.
    Also two estimates of L_data, in the standardized units of this region:
        L_data_seen:       from the seen training events. Sets the bounds: it is all a network of this region can know.
        L_data_all_events: from all training events. Only for comparison, and for the limit of the bound in the
                           distance plot (the slope of the target, which no network of this region has seen).
    """
    n_train, n_val, n_test = len(train_raw[0]), len(val_raw[0]), len(test_raw[0])
    if region["variable"] is None: # The reference: every event is seen
        seen_train = np.ones(n_train, dtype=bool)
        seen_val = np.ones(n_val, dtype=bool)
        unseen_test = np.zeros(n_test, dtype=bool)
        z_test, low, high = None, None, None
    else:
        z_train = cut_variable(train_raw[0], region["variable"])
        low, high = unseen_limits(z_train, region["unseen_percentiles"])
        seen_train = ~is_unseen(z_train, low, high)
        seen_val = ~is_unseen(cut_variable(val_raw[0], region["variable"]), low, high)
        z_test = cut_variable(test_raw[0], region["variable"])
        unseen_test = is_unseen(z_test, low, high)

    X_train = train_raw[0][torch.from_numpy(seen_train)]
    y_train = train_raw[1][torch.from_numpy(seen_train)]
    X_val = val_raw[0][torch.from_numpy(seen_val)]
    y_val = val_raw[1][torch.from_numpy(seen_val)]

    # Standardized with the seen training events only: the unseen region must not leak in through the mean and std.
    # L is a slope in these standardized units.
    mean, std = X_train.mean(dim=0), X_train.std(dim=0)
    train = ((X_train - mean) / std, y_train)
    val = ((X_val - mean) / std, y_val)
    test = ((test_raw[0] - mean) / std, test_raw[1])

    L_data_seen = lipschitz_bound_estimate_of_data(train[0], train[1], norm=2)
    if region["variable"] is None:
        L_data_all_events = L_data_seen # The same events
    else:
        L_data_all_events = lipschitz_bound_estimate_of_data((train_raw[0] - mean) / std, train_raw[1], norm=2)

    print(f"Region {region['name']}: {region_title(region['variable'], low, high)}, {len(X_train)} training and "
          f"{len(X_val)} validation events seen, {unseen_test.sum()} of {n_test} test events unseen. "
          f"L_data of the seen events = {L_data_seen:.3f}, of all events = {L_data_all_events:.3f}")
    return dict(name=region["name"], variable=region["variable"], low=low, high=high, train=train, val=val, test=test,
                z_test=z_test, unseen_test=unseen_test, L_data_seen=L_data_seen, L_data_all_events=L_data_all_events)


def region_title(variable, low, high):
    """The unseen band in words, e.g. 'unseen 1.37 < |y*|', for the printout and the plot titles."""
    if variable is None:
        return "everything seen"
    label = VARIABLES[variable]["label"]
    unit = VARIABLES[variable]["unit"]
    if np.isinf(high):
        return f"unseen {label} > {low:.3g} {unit}".strip()
    return f"unseen {low:.3g} < {label} < {high:.3g} {unit}".strip()


# ======== FUNCTIONS: TRAINING ============#
def extrapolation_one_seed(regions, L_ratios, train_unconstrained, model_params, training_params, input_norm, seed,
                           n_train_all, n_workers):
    """
    For one seed: on every region one Lipschitz network per L_ratio (L = L_ratio * L_data of the seen training events)
    and, if train_unconstrained, one unconstrained network, all trained in parallel. L_ratios may be only the bounds
    that are not saved yet.
    training_params: num_epochs, max_iter and lr_patience are given in epochs of ALL training events, and are converted
    to the same number of gradient steps on the seen events of each region.
    Returns one dictionary per network, in the order (region, then L, the unconstrained network last): the region, L_ratio
    and L (None for the unconstrained network), the losses per epoch, the test predictions (all test events), the
    trained weights, the MSE and MAE on the seen and on the unseen test events, and the largest slope it uses.
    """
    jobs = []
    infos = []       # What each job is: the region, the bound, the number of training events, the epochs it is allowed
    job_regions = [] # The region of each job, for the seen and unseen test events after the training
    for region in regions:
        n_train = len(region["train"][0])
        num_epochs = epochs_for_same_steps(training_params["num_epochs"], n_train_all, n_train,
                                           training_params["batch_size"])
        max_iter = epochs_for_same_steps(training_params["max_iter"], n_train_all, n_train,
                                         training_params["batch_size"])
        lr_patience = epochs_for_same_steps(training_params["lr_patience"], n_train_all, n_train,
                                            training_params["batch_size"])
        fit_settings = dict(trn_data=region["train"], val_data=region["val"], test_data=region["test"], seed=seed,
                            lr=training_params["lr"], batch_size=training_params["batch_size"], num_epochs=num_epochs,
                            max_iter=max_iter, lr_patience=lr_patience)

        # The output starts at the mean target of the seen training events
        region_model_params = dict(**model_params, output_bias_init=float(region["train"][1].mean()))

        for L_ratio in L_ratios:
            L = L_ratio * region["L_data_seen"]
            lipschitz_kwargs = dict(**region_model_params, lipschitz_bound=float(L), input_norm=input_norm)
            jobs.append(dict(model_cls=LipschitzModel, model_kwargs=lipschitz_kwargs, **fit_settings))
            infos.append(dict(region=region["name"], L_ratio=L_ratio, L=float(L), n_train=n_train,
                              num_epochs=num_epochs))
            job_regions.append(region)
        if train_unconstrained:
            jobs.append(dict(model_cls=UnconstrainedModel, model_kwargs=region_model_params, **fit_settings))
            infos.append(dict(region=region["name"], L_ratio=None, L=None, n_train=n_train, num_epochs=num_epochs))
            job_regions.append(region)

    print(f"Seed {seed}: training {len(jobs)} networks")
    results = fit_many(jobs, n_workers=n_workers)

    for job, info, region, result in zip(jobs, infos, job_regions, results):
        result.update(info)
        model = job["model_cls"](**job["model_kwargs"]) # The trained network, rebuilt from its weights
        model.load_state_dict(result["state_dict"])

        errors = region["test"][1].numpy()[:, 0] - result["predictions"][:, 0] # Truth - prediction, log10 |M|^2
        unseen = region["unseen_test"]
        result["MSE_seen"] = float(np.mean(errors[~unseen]**2))
        result["MAE_seen"] = float(np.mean(np.abs(errors[~unseen])))
        if unseen.any():
            result["MSE_unseen"] = float(np.mean(errors[unseen]**2))
            result["MAE_unseen"] = float(np.mean(np.abs(errors[unseen])))
        else: # The reference region has no unseen events
            result["MSE_unseen"] = np.nan
            result["MAE_unseen"] = np.nan
        result["max_slope"], result["slope_999"] = used_slope(model, region["test"][0], input_norm)
    return results


def print_extrapolation_summary(results):
    """One line per network: the region, the test errors on the seen and unseen events, the slope, the training."""
    print(f"{'region':>21} {'L/L_seen':>8} {'MSE seen':>10} {'MSE unseen':>11} {'MAE seen':>9} {'MAE unseen':>11} "
          f"{'slope':>7} {'epochs':>7} {'best':>5}")
    for result in results:
        name = "none" if result["L_ratio"] is None else f"{result['L_ratio']:g}"
        val_losses = np.array(result["val_losses"])
        best = int(np.argmin(val_losses)) + 1
        # train() only goes back to the best weights when early stopping ends the training
        cap = "  hit the cap: last weights, not the best" if len(val_losses) == result["num_epochs"] else ""
        print(f"{result['region']:>21} {name:>8} {result['MSE_seen']:10.3e} {result['MSE_unseen']:11.3e} "
              f"{result['MAE_seen']:9.4f} {result['MAE_unseen']:11.4f} {result['max_slope']:7.3f} "
              f"{len(val_losses):7d} {best:5d}{cap}")


def find_network(results, region_name, L_ratio):
    """The network of one seed trained on one region, with bound L_ratio (None: the unconstrained one)."""
    for result in results:
        if result["region"] == region_name and result["L_ratio"] == L_ratio:
            return result


def print_final_table(all_results, regions, L_ratios, y_true):
    """
    The MAE on the seen and on the unseen test events of every region, the mean over the seeds, next to the MAE of the
    networks trained on all events on the same unseen events. The ratio of the two is the cost of not having seen them.
    """
    print(f"\nMean over {len(all_results)} seeds:")
    print(f"{'region':>21} {'network':>14} {'MAE seen':>9} {'MAE unseen':>11} {'all seen':>9} {'ratio':>6}")
    networks = list(L_ratios) + [None]
    for region in regions:
        if region["variable"] is None:
            continue
        unseen = region["unseen_test"]
        for L_ratio in networks:
            name = "unconstrained" if L_ratio is None else f"{L_ratio:g} L_data"
            mae_seen = []
            mae_unseen = []
            mae_reference = [] # The network of the same kind trained on all events, on the same unseen test events
            for results in all_results:
                network = find_network(results, region["name"], L_ratio)
                mae_seen.append(network["MAE_seen"])
                mae_unseen.append(network["MAE_unseen"])
                reference = find_network(results, REFERENCE, L_ratio)
                mae_reference.append(np.mean(np.abs(y_true[unseen] - reference["predictions"][unseen, 0])))
            ratio = np.mean(mae_unseen) / np.mean(mae_reference)
            print(f"{region['name']:>21} {name:>14} {np.mean(mae_seen):9.4f} {np.mean(mae_unseen):11.4f} "
                  f"{np.mean(mae_reference):9.4f} {ratio:6.1f}")


# ======== FUNCTIONS: PLOTS ============#
def bin_edges(z_test, low, high, n_bins):
    """
    Bins of about equal width over the cut variable of the test events, up to its 99.9th percentile (beyond it there are
    too few events), with the limits of the unseen band as bin edges: no bin mixes seen and unseen events.
    """
    z_min = float(z_test.min())
    z_max = float(np.percentile(z_test, 99.9))
    width = (z_max - z_min) / n_bins
    points = [z_min, low] # The edges of the pieces: below the band, the band, above the band
    if not np.isinf(high):
        points.append(high)
    points.append(z_max)

    edges = [z_min]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(round((b - a) / width))) # Bins in this piece, of about the width of the others
        edges.extend(np.linspace(a, b, n + 1)[1:])
    return np.array(edges)


def bins_of(x, edges, min_events):
    """
    For every bin of x with at least min_events test events: where its point is drawn (the mean x of its events, which
    also works for logarithmic bins) and a boolean array, True for the test events in the bin.
    Bins with fewer events are left out: their mean would rest on a handful of events.
    """
    centres = []
    in_bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (x >= lo) & (x < hi)
        if in_bin.sum() >= min_events:
            centres.append(x[in_bin].mean())
            in_bins.append(in_bin)
    return np.array(centres), in_bins


def measure_in_bins(all_results, region_name, L_ratio, measure, y_true, in_bins):
    """
    One measure of the networks of one region with bound L_ratio (None: the unconstrained ones), in every bin.
        "bias":   the mean of truth - prediction. One row per seed, one column per bin.
        "MAE":    the mean of |truth - prediction|. One row per seed, one column per bin.
        "spread": the standard deviation of the prediction between the seeds, for every event, averaged in the bin.
                  How much the extrapolation depends on the random start of the network. One row.
    """
    if measure == "spread":
        predictions = []
        for results in all_results:
            predictions.append(find_network(results, region_name, L_ratio)["predictions"][:, 0])
        spread = np.std(np.array(predictions), axis=0, ddof=1) # One value per event, over the seeds
        row = []
        for in_bin in in_bins:
            row.append(spread[in_bin].mean())
        return np.array([row])

    values = []
    for results in all_results:
        error = y_true - find_network(results, region_name, L_ratio)["predictions"][:, 0]
        if measure == "MAE":
            error = np.abs(error)
        row = []
        for in_bin in in_bins:
            row.append(error[in_bin].mean())
        values.append(row)
    return np.array(values)


def plot_errorbars(ax, x, values, color, label):
    # The mean over the seeds, with the lowest and highest seed as error bar (as plot_scan in Simulation_utils)
    mean = values.mean(axis=0)
    error = [mean - values.min(axis=0), values.max(axis=0) - mean]
    ax.errorbar(x, mean, yerr=error, fmt="o-", color=color, label=label)


def plot_in_bins(all_results, region, measure, x, edges, y_true, L_ratios, x_label, plot_dir, file_name, band=None,
                 log_x=False, show_bound=False, min_events=20):
    """
    Top panel: one measure ("bias", "MAE" or "spread", see measure_in_bins) in bins of x (a cut variable, or the distance
    to the nearest seen training event) for the networks trained on the seen events of this region: the Lipschitz
    networks in shades of orange, the unconstrained network in grey, the mean over the seeds with the lowest and highest
    seed as error bar. Dashed, in the same colours: the networks trained on all events (the mean over the seeds), what
    the networks reach when they have seen these events.
    band: (low, high) of the unseen band, shaded grey in both panels (None: no shading, for the distance).
    show_bound: the limit the bound sets on the error at a distance d from the nearest training event, dotted, for each
    Lipschitz network. The network changes by at most L d and the target by at most L_target d, so
        |error| <= |error at the nearest training event| + (L + L_target) d.
    Drawn is (L + L_target) d: the first term is about the MAE on the seen events, small next to it. L_target is
    estimated by the L_data of all training events, itself a lower estimate, so the line is an estimate of the limit.
    Bottom panel: the number of test events in every bin.
    """
    centres, in_bins = bins_of(x, edges, min_events)
    shades = plt.cm.Oranges(np.linspace(0.5, 0.9, len(L_ratios)))
    # Two panels on the same x axis: the measure on top, the number of events below (half as high)
    fig, (ax, ax_hist) = plt.subplots(2, 1, figsize=(PANEL_SIZE[0], 1.5 * PANEL_SIZE[1]), sharex=True,
                                      gridspec_kw=dict(height_ratios=[2, 1], hspace=0.08))

    for i in range(len(L_ratios)):
        values = measure_in_bins(all_results, region["name"], L_ratios[i], measure, y_true, in_bins)
        plot_errorbars(ax, centres, values, shades[i], f"{L_ratios[i]:g}" + r" $L_\mathrm{data}$")
        reference = measure_in_bins(all_results, REFERENCE, L_ratios[i], measure, y_true, in_bins)
        ax.plot(centres, reference.mean(axis=0), color=shades[i], ls="--")
    values = measure_in_bins(all_results, region["name"], None, measure, y_true, in_bins)
    plot_errorbars(ax, centres, values, C_UNCONSTRAINED, "Unconstrained")
    reference = measure_in_bins(all_results, REFERENCE, None, measure, y_true, in_bins)
    ax.plot(centres, reference.mean(axis=0), color=C_UNCONSTRAINED, ls="--")
    ax.plot([], [], color="black", ls="--", label="All events seen") # One legend entry for all the dashed lines

    if show_bound:
        d = np.geomspace(edges[0], edges[-1], 50)
        for i in range(len(L_ratios)):
            L = L_ratios[i] * region["L_data_seen"]
            ax.plot(d, (L + region["L_data_all_events"]) * d, color=shades[i], ls=":")
        ax.plot([], [], color="black", ls=":", label="Limit of the bound")

    if measure == "bias":
        ax.axhline(0, color="black", lw=0.8) # No bias: the network is right on average
        ax.set_ylabel(r"Mean truth $-$ prediction")
    elif measure == "MAE":
        ax.set_yscale("log")
        ax.set_ylabel("MAE")
    else:
        ax.set_yscale("log")
        ax.set_ylabel("Spread between seeds")
    ax.set_title(region_title(region["variable"], region["low"], region["high"])) # The plots look alike otherwise

    ax_hist.hist(x, bins=edges, histtype="step", color="black")
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel(x_label)
    ax_hist.set_ylabel("Test events")
    if log_x:
        ax_hist.set_xscale("log")
    if band is not None:
        ax.axvspan(band[0], band[1], color="0.9", lw=0, zorder=0)
        ax_hist.axvspan(band[0], band[1], color="0.9", lw=0, zorder=0)

    # Matplotlib lists the plain lines (dashed, dotted) before the error bars: put the networks first
    handles, labels = ax.get_legend_handles_labels()
    n_plain = 2 if show_bound else 1
    handles = handles[n_plain:] + handles[:n_plain]
    labels = labels[n_plain:] + labels[:n_plain]
    # Below the figure: the lines fill the top panel
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    save_figure(fig, plot_dir, file_name)


def main():
    # DEFINING PATHS AND PARAMETERS
    # The cut regions, see HOW 2. unseen_percentiles: the band of the cut variable left out of the training and
    # validation events, in percentiles over the training events
    REGIONS = [
        dict(name="y_star_extrapolation", variable="abs_y_star", unseen_percentiles=(80, 100)),
        dict(name="pT_extrapolation", variable="pT_g", unseen_percentiles=(80, 100)),
        dict(name="y_star_interpolation", variable="abs_y_star", unseen_percentiles=(50, 70)),
        dict(name=REFERENCE, variable=None, unseen_percentiles=None),
    ]
    SEEDS = [0, 1, 2, 3, 4] # A different network start for every seed: the spread of the extrapolation
    # The bounds, as multiples of the L_data of the seen training events of each region. As in Scaling_test: at 1 L_data
    # the bound limits the network, at 2 L_data it no longer does on the training events. 10 L_data: the architecture
    # of the Lipschitz networks without a bound that limits it (see WHY)
    L_RATIOS = [1.0, 2.0, 10.0]
    N_WORKERS = 6 # Networks trained at the same time: the Mac has 6 fast cores. 12 networks per seed = 2 full rounds

    # The same training settings as the other tests. num_epochs, max_iter and lr_patience are in epochs of ALL training
    # events (445 steps each), and every region gets the same number of steps (see epochs_for_same_steps)
    LR = 3e-3 # The learning rate at the start
    LR_PATIENCE = 5 # Halve the learning rate when the validation loss has not improved for more than this long
    BATCH_SIZE = 1024
    NUM_EPOCHS = 200 # The cap: 200 * 445 = 89000 gradient steps for every network
    MAX_ITER = 20 # Early stopping patience: stop when the validation loss has not improved for this long
    DEPTH = 3
    HIDDEN_DIM = 64

    N_BINS = 30 # Bins of the cut variables in the plots (the distance gets half as many, logarithmic)
    MIN_EVENTS = 20 # Bins with fewer test events are not drawn

    if QUICK:
        SEEDS = [0, 1] # Two, so the spread between the seeds can be tested too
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
    assert data.shape[1] == 10, "cut_variable reads the pT + angles columns by their position"

    # TRAIN-VALIDATION-TEST SPLIT of all events, still in physical units: the cuts are made on the raw inputs, and each
    # region is standardized with its own seen training events (in prepare_region)
    train_raw, val_raw, test_raw = split_sim_data(data, log_target)
    n_train_all = len(train_raw[0])
    # A copy, not a view: sending a tensor to the training processes moves it to new (shared) memory, and a numpy view
    # made before that still points at the old, freed memory, which fills with garbage
    y_true = test_raw[1].numpy()[:, 0].copy()

    regions = []
    for region in REGIONS:
        regions.append(prepare_region(region, train_raw, val_raw, test_raw))

    # TRAINING AND EVALUATION OF NETWORKS
    # output_bias_init is not here: it is the mean target of the seen training events, set in extrapolation_one_seed
    model_params = dict(input_dim=data.shape[1], hidden_dim=HIDDEN_DIM, output_dim=1, depth=DEPTH)
    training_params = dict(lr=LR, lr_patience=LR_PATIENCE, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE,
                           max_iter=MAX_ITER)

    # One file per seed (Results/Extrapolation_test/extrapolation_seed<seed>.pkl), saved as soon as the seed is done.
    # A seed that is already saved with the same settings is loaded, and only the networks it does not have yet are
    # trained and added to it: seeds and bounds can be added later without training the saved networks again.
    # So the bounds are not part of the settings (the files of the first run have them: they are left out of the check)
    settings = dict(regions=REGIONS, model_params=model_params, training_params=training_params, input_norm=INPUT_NORM)
    all_results = [] # One list of networks per seed
    for seed in SEEDS:
        file_name = os.path.join(results_dir(TEST_NAME), f"extrapolation{ending}_seed{seed}.pkl")
        results = [] # The saved networks of this seed, if any
        if os.path.exists(file_name):
            saved = load_results(file_name)
            saved_settings = dict(saved["settings"])
            saved_settings.pop("L_ratios", None) # Only in the files of the first run
            if saved_settings == settings:
                results = saved["results"]

        # The networks of this seed that are not saved yet: every network is trained on all regions at once, so a bound
        # that is saved is saved for every region
        saved_ratios = []
        for result in results:
            saved_ratios.append(result["L_ratio"])
        missing_ratios = []
        for L_ratio in L_RATIOS:
            if L_ratio not in saved_ratios:
                missing_ratios.append(L_ratio)
        train_unconstrained = None not in saved_ratios

        if len(missing_ratios) > 0 or train_unconstrained:
            new_results = extrapolation_one_seed(regions, missing_ratios, train_unconstrained, model_params,
                                                 training_params, INPUT_NORM, seed, n_train_all, N_WORKERS)
            results = results + new_results
            save_results(dict(settings=settings, results=results), file_name)
        else:
            print(f"Seed {seed} is already done: {file_name}")
        print_extrapolation_summary(results)
        all_results.append(results)

    print_final_table(all_results, regions, L_RATIOS, y_true)

    # PLOTTING: four plots per region (not for the reference, which has no unseen events)
    for region in regions:
        if region["variable"] is None:
            continue
        variable = VARIABLES[region["variable"]]
        x_label = variable["label"]
        if variable["unit"]:
            x_label = x_label + f" [{variable['unit']}]"

        # The error, the MAE and the spread between the seeds against the cut variable
        z_edges = bin_edges(region["z_test"], region["low"], region["high"], N_BINS)
        band = (region["low"], min(region["high"], z_edges[-1])) # The unseen band, up to the end of the x axis
        for measure in ["bias", "MAE", "spread"]:
            if measure == "spread" and len(SEEDS) < 2:
                continue
            plot_in_bins(all_results, region, measure, region["z_test"], z_edges, y_true, L_RATIOS, x_label, PLOT_DIR,
                         f"{measure.lower()}_{region['name']}{ending}.pdf", band=band, min_events=MIN_EVENTS)

        # The MAE against the distance to the nearest seen training event, in the standardized inputs of the region:
        # the distance the bound is about (l2, as the norm of the networks)
        distance = cKDTree(region["train"][0].numpy()).query(region["test"][0].numpy(), k=1, p=2)[0]
        d_edges = np.geomspace(np.percentile(distance, 0.5), np.percentile(distance, 99.9), N_BINS // 2 + 1)
        plot_in_bins(all_results, region, "MAE", distance, d_edges, y_true, L_RATIOS,
                     "Distance to the nearest training event", PLOT_DIR, f"mae_vs_distance_{region['name']}{ending}.pdf",
                     log_x=True, show_bound=True, min_events=MIN_EVENTS)
    return

# The networks are trained in parallel processes, which on macOS start a fresh Python that imports this file.
# The guard makes sure only the original process runs main().
if __name__ == "__main__":
    main()
