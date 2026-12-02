# PLOTTING HEATMAPS OF THE L SCAN RESULTS

##### IMPORTS #####
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")) # For accessing Simulation_utils.py
from Simulation_utils import (cartesian_to_pt_angles, get_simulated_data, get_scan_data, mandelstam_calculation,
                              split_sim_data, PANEL_SIZE)
from L_scan_logu_logt import L_RATIOS # The bounds of the Mandelstam L scan, in units of L_data
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.stats import binned_statistic_2d

##### CONSTANTS AND PREDEFINED VARIABLES #####
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "zg.npy")  # The simulated data
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Plots", "Heatmaps")  # The folder for the plots

##### PLOTTING FUNCTIONS #####
def plot_amplitude_dependence(amplitudes, x1, x2, title, x_title="X1", y_title="X2", SAVE_DIR=SAVE_DIR, statistic="mean", colorbar_title=r"Mean Magnitude ($\log_{10}|M|^2$)"):
    """
    Plotting the amplitude as a function of the two independent variables to see if there are structures in the data that is interesting to the network. This will be a 2D histogram/heatmap
    """
    # Compute the mean of z in each 2D bin
    stat, x1_edge, x2_edge, _ = binned_statistic_2d(
        x1, x2, amplitudes, statistic=statistic, bins=40 # "std": the spread in each bin, ~0 if (x1, x2) determine |M|^2
    )

    # Plot using pcolormesh (transpose stat so axes align properly)
    plt.pcolormesh(x1_edge, x2_edge, stat.T, cmap="summer")
    plt.colorbar(label=colorbar_title)
    plt.xlabel(x_title)
    plt.ylabel(y_title)
    plt.savefig(os.path.join(SAVE_DIR, title + ".pdf"))
    plt.close()
    return

def plot_event_count(x1, x2, title, x_title="X1", y_title="X2", SAVE_DIR=SAVE_DIR, cmap="viridis"):
    """
    The number of events in each 2D bin: where the data is dense and where it is sparse. Same 40 x 40 bins as the heatmaps.
    """
    plt.hist2d(x1, x2, bins=40, cmap=cmap, norm=LogNorm(), cmin=1, ) # log colours: the counts span several orders of magnitude. cmin=1: empty bins stay white
    plt.colorbar(label="Events")
    plt.xlabel(x_title)
    plt.ylabel(y_title)
    plt.savefig(os.path.join(SAVE_DIR, title + ".pdf"))
    plt.close()
    return

def plot_amplitude_error(truth, predictions, x1, x2, title, vmax, x_title="X1", y_title="X2", SAVE_DIR=SAVE_DIR):
    """
    Calculating and plotting the errors (prediction - truth) of the predictions as a function of the two independent
    variables. Saving a pdf of the plot.
    Input:
        truth: The true values of the amplitudes
        predictions: The predicted values of the amplitudes, for the same events in the same order
        x1: The first independent variable (e.g. log(-t))
        x2: The second independent variable (e.g. log(-u))
        title: The title of the plot (used for saving the plot)
        vmax: The end of the colour range, which runs from -vmax to vmax. Bins beyond it get the end colours (the arrows
              on the colour bar).
        x_title: The title of the x-axis, must correspond to the variable x1
        y_title: The title of the y-axis, must correspond to the variable x2
    """
    # Compute the errors
    errors = predictions - truth

    # Compute the mean of errors in each 2D bin
    stat, x1_edge, x2_edge, _ = binned_statistic_2d(
        x1, x2, errors, statistic="mean", bins=40
    )

    # Plot using pcolormesh (transpose stat so axes align properly). A diverging colour map, white at zero error:
    # red where the network predicts too high, blue where it predicts too low
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    mesh = ax.pcolormesh(x1_edge, x2_edge, stat.T, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    fig.colorbar(mesh, ax=ax, extend="both", label=r"$\overline{\mathrm{Prediction} - \mathrm{truth}}$ ($\log_{10}|M|^2$)")
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    os.makedirs(SAVE_DIR, exist_ok=True)
    fig.savefig(os.path.join(SAVE_DIR, title + ".pdf"))
    plt.close(fig)
    return

def plot_gradients(z, x1, x2, title, x_title="X1", y_title="X2", SAVE_DIR=SAVE_DIR):
    """
    Plotting the gradients of the mapping in the two independent variables
    """
    # Compute the gradients of z in each 2D bin
    stat_x1, x1_edge, x2_edge, _ = binned_statistic_2d(
        x1, x2, z, statistic="mean", bins=40
    )

##### PROCEDURES FOR PLOTTING ####
def plot_truth_amplitude_dependence():
    """
    Sequence for plotting the truth distributions of the initial data.
    To be modified if needed.
    """
    # LOAD AND TRANSFORM THE DATA
    data, amplitudes = get_simulated_data(DATA_PATH)

    # MANDELSTAM VARIABLES
    s, t, u, invariant = mandelstam_calculation(data)
    log_t_minus, log_u_minus = np.log10(-t), np.log10(-u)
    log_amplitudes = np.log10(amplitudes)
    data_mandelstam = np.column_stack((log_t_minus, log_u_minus)) # Only the independent variables: s = m_Z^2 - t - u
    
    plot_amplitude_dependence(log_amplitudes, log_u_minus, log_t_minus, title ="truth_amp_logu_logy", x_title=r"$\log_{10}(-u)$", y_title=r"$\log_{10}(-t)$")

    # CYLINDRICAL
    data = cartesian_to_pt_angles(data=data) # Columns: E_1, E_2, E_Z, pT_Z, phi_Z, y_Z, E_g, pT_g, phi_g, y_g
    pT_g = data[:, 7]   # gluon pT (the same as pT_Z in every event)
    y_g = data[:, 9]    # gluon rapidity in the lab frame
    y_boost = 0.5 * np.log(data[:, 0] / data[:, 1])   # rapidity of the parton CM frame (q1 moves along +z)
    y_star = y_g - y_boost   # gluon rapidity in the parton CM frame
    log_pT_g = np.log10(pT_g) # log scale: |M|^2 grows like 1/pT^2 at small pT

    # Lab frame: y_g still contains the boost, so each bin averages over events with different |M|^2
    plot_amplitude_dependence(log_amplitudes, log_pT_g, y_g, title="truth_amp_cylindrical_lab", x_title=r"$\log_{10}(p_{T,g}$ / GeV)", y_title=r"$y_g$")

    # Parton CM frame: |M|^2 = c (cosh(2 y*) + m_Z^2 / pT^2), so this pair determines |M|^2
    plot_amplitude_dependence(log_amplitudes, log_pT_g, y_star, title="truth_amp_cylindrical_cm", x_title=r"$\log_{10}(p_{T,g}$ / GeV)", y_title=r"$y^*_g$")

    # STD MAPS: the spread of log10 |M|^2 inside each bin, i.e. how much the two plotted variables leave undetermined
    std_title = r"Std of $\log_{10}|M|^2$"
    plot_amplitude_dependence(log_amplitudes, log_u_minus, log_t_minus, title="truth_amp_std_logu_logt", x_title=r"$\log_{10}(-u)$", y_title=r"$\log_{10}(-t)$", statistic="std", colorbar_title=std_title)
    plot_amplitude_dependence(log_amplitudes, log_pT_g, y_g, title="truth_amp_std_cylindrical_lab", x_title=r"$\log_{10}(p_{T,g}$ / GeV)", y_title=r"$y_g$", statistic="std", colorbar_title=std_title)
    plot_amplitude_dependence(log_amplitudes, log_pT_g, y_star, title="truth_amp_std_cylindrical_cm", x_title=r"$\log_{10}(p_{T,g}$ / GeV)", y_title=r"$y^*_g$", statistic="std", colorbar_title=std_title)

    # EVENT COUNTS: how many events populate each bin
    plot_event_count(log_t_minus, log_u_minus, title="truth_event_count", x_title=r"$\log_{10}(-t)$", y_title=r"$\log_{10}(-u)$")
    plot_event_count(log_pT_g, y_g, title="truth_event_count_cylindrical_lab", x_title=r"$\log_{10}(p_{T,g}$ / GeV)", y_title=r"$y_g$")
    plot_event_count(log_pT_g, y_star, title="truth_event_count_cylindrical_cm", x_title=r"$\log_{10}(p_{T,g}$ / GeV)", y_title=r"$y^*_g$")
    return

def plot_amp_errors_L_scan():
    """
    Sequence for plotting the errors of the networks of the Mandelstam L scan over (log10(-t), log10(-u)): one map per
    network, with the prediction for every test event averaged over the seeds.
    """
    # GETTING TRUTH DATA: The mandelstam variables and the test set
    # Test set has same events always by design.
    data, amplitudes = get_simulated_data(DATA_PATH)
    s, t, u, invariant = mandelstam_calculation(data)
    data_mandelstam = np.column_stack((np.log10(-t), np.log10(-u)))
    train_data, val_data, test_data = split_sim_data(data_mandelstam, np.log10(amplitudes))
    log_t_test = test_data[0][:, 0].numpy()
    log_u_test = test_data[0][:, 1].numpy()
    y_test = test_data[1][:, 0].numpy() # The truth, log10 |M|^2

    # GETTING PREDICTIONS OF THE NETWORKS
    RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Results", "L_scan_logu_logt")  # The folder for the results
    all_results, settings = get_scan_data(RESULTS_DIR, "L_scan_logt_logu", [0, 1, 2, 3, 4]) # REMEMBER TO ADD BACK THE SEEDS RAN
    assert len(settings["L_arr"]) == len(L_RATIOS), "L_RATIOS in L_scan_logu_logt.py does not match the saved scan"
    network_ratios = list(L_RATIOS) + [None] # The bound of network i in units of L_data. None: the unconstrained network

    # The prediction of every network for every test event, averaged over the seeds
    mean_predictions = []
    for i in range(len(network_ratios)):
        seed_predictions = []
        for results in all_results: # One list of networks per seed
            seed_predictions.append(results[i]["predictions"][:, 0]) # [:, 0]: from shape (n, 1) to (n,)
        mean_predictions.append(np.mean(seed_predictions, axis=0))

    # PLOTTING. Every network gets its own colour range, to show the structure of its errors: compare the maps by their
    # pattern, and their sizes by the numbers on the colour bars. A few bins at the sparse edges of the data hold few
    # events and large errors, so the range is set by the 99th percentile of |mean error| over the bins, not the
    # largest bin. The few bins beyond it get the end colours.
    for i in range(len(network_ratios)):
        stat = binned_statistic_2d(log_t_test, log_u_test, mean_predictions[i] - y_test, statistic="mean", bins=40)[0]
        vmax = np.nanpercentile(np.abs(stat), 99) # nan: the empty bins
        if network_ratios[i] is None:
            title = "error_logt_logu_unconstrained"
        else:
            title = "error_logt_logu_L" + f"{network_ratios[i]:.2f}".replace(".", "p") # No dots in file names (LaTeX)
        print(f"{title}: colour range +- {vmax:.2e}")
        plot_amplitude_error(y_test, mean_predictions[i], log_t_test, log_u_test, title, vmax,
                             x_title=r"$\log_{10}(-t)$", y_title=r"$\log_{10}(-u)$", SAVE_DIR=os.path.join(SAVE_DIR, "Deviations_logu_logt"))
    return





##### MAIN #####
def main():
    # Plotting the truth values for the distributionds
    #plot_truth_amplitude_dependence()

    # Plotting the errors of the L_scan results of the networks
    plot_amp_errors_L_scan()
    return

if __name__ == "__main__":
    main()
