# WHAT: Scaling study on the Mandelstam inputs log10(-t), log10(-u): the test error of the Lipschitz networks and of the
#       unconstrained network as a function of the number of training events.
# WHY: A Lipschitz network has a stronger inductive bias. If the bound is informed by the data, it may need fewer events
#      than the unconstrained network to reach the same error, and the difference should shrink as the data grows.
# HOW: The same procedure as Scaling_test.py, only with the Mandelstam inputs:
#     1. Split 60-20-20 and standardize with ALL training events. The L_data of all training events sets the bounds.
#     2. For every seed and fraction: a random subset of the training and validation events (the subsets of one seed lie
#        inside each other). The test set is always complete. The L_data of each subset is recorded too.
#     3. On every subset: one Lipschitz network per L_RATIO and one unconstrained network, all with the same number of
#        gradient steps (scaling_one_seed in Scaling_test.py).
#     4. Each seed is saved as soon as it is done. No plots here: they come later, from the saved results.

# RUN (from the Scripts folder):  python Scaling_logu_logt.py           the full study
#                                 python Scaling_logu_logt.py --quick   a test of a few minutes: 2 fractions, 1 seed, 2 epochs

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")) # For accessing Simulation_utils.py
from Simulation_utils import (get_simulated_data, mandelstam_calculation, lipschitz_bound_estimate_of_data, split_sim_data, standardize,
                              save_results, load_results, TRAIN_VERSION)
# The training of one seed on all subsets is the same as in the earlier scaling test, so it is taken from there
# (Scaling_test.py is in this folder). The two studies then differ only in their inputs.
from Scaling_test import scaling_one_seed, print_scaling_summary


# FOLDER HANDLING
SIM_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_PATH = os.path.join(SIM_DIR, "zg.npy")
RESULTS_DIR = os.path.join(SIM_DIR, "Results", "Scaling_logu_logt")  # the result files, and the networks in <file>_models
INPUT_NORM = "l2"                 # the norm of the bound: the same as the L_data estimate (norm=2)
MAX_CORES = 6                     # networks trained at the same time (the 6 fast cores of the Mac)
QUICK = "--quick" in sys.argv     # a test of the whole script in a few minutes, before the long run

# HYPERPARAMETERS: the same as the L scan (L_scan_logu_logt.py)
SEEDS = [0, 1, 2, 3, 4] # A different subset and a different network start for every seed
BATCH_SIZE = 1024
DEPTH = 3
HIDDEN_DIM = 64
NUM_EPOCHS = 200 # In epochs of ALL training events: 200 * 445 = 89000 gradient steps for every network, on every subset
MAX_ITER = 20
LR = 3e-3
LR_PATIENCE = 5 # After LR_PATIENCE epochs without improvement in the validation loss, the learning rate is halved


# TEST ARRAYS
FRACTIONS = [0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 1.0] # The fractions of the training and validation events
# The bounds, as multiples of the L_data of ALL training events. From the L scan: 0.9 L_data leaves a floor, 1.27 L_data
# was the best network of the scan. 1.0: the tightest bound without a floor (L_data = the bound derived from |M|^2).
# 2.0: as in the earlier scaling test, for the comparison with the pT + angles basis.
L_RATIOS = [1.0, 1.27, 2.0]

if QUICK:
    SEEDS = [0]
    FRACTIONS = [FRACTIONS[0], FRACTIONS[-1]]  # only the smallest and the largest subset
    NUM_EPOCHS = 2
    MAX_ITER = 2
    LR_PATIENCE = 1
ENDING = "_quick" if QUICK else ""  # the quick run gets its own files, so it never overwrites the full run


def main():
    # LOAD AND TRANSFORM THE DATA
    data, amplitudes = get_simulated_data(DATA_PATH)
    s, t, u, invariant = mandelstam_calculation(data)
    log_t_minus, log_u_minus = np.log10(-t), np.log10(-u)
    log_amplitudes = np.log10(amplitudes)
    data_mandelstam = np.column_stack((log_t_minus, log_u_minus)) # Only the independent variables: s = m_Z^2 - t - u

    # TRAIN-VALIDATION-TEST SPLIT of all events, then standardized inputs. The subsets are taken from these training and
    # validation events, and the test set is the same for every subset.
    # Standardized with ALL training events, not with each subset: L is a slope in standardized units, so one
    # standardization keeps L the same quantity on every subset.
    train_data, val_data, test_data = split_sim_data(data_mandelstam, log_amplitudes)
    train_data, val_data, test_data = standardize(train_data, val_data, test_data)

    # L OF ALL TRAINING EVENTS: sets the bounds of the networks on every subset
    L_data_all = lipschitz_bound_estimate_of_data(train_data[0], train_data[1], n_neighbours=10, norm=2, max_cores=None)
    L_arr = L_data_all * np.array(L_RATIOS)
    print(f"L_data of all training events = {L_data_all:.3f} (l2), bounds L = {np.round(L_arr, 3)}")

    # TRAINING AND EVALUATION OF NETWORKS
    # No output_bias_init here: scaling_one_seed sets it to the mean target of each training subset
    model_params = dict(input_dim=train_data[0].shape[1], hidden_dim=HIDDEN_DIM, output_dim=1, depth=DEPTH)
    training_params = dict(lr=LR, lr_patience=LR_PATIENCE, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE, max_iter=MAX_ITER)

    # One file per seed, saved as soon as the seed is done. A seed that is already saved with the same settings is
    # loaded instead of trained again, so seeds can be added later.
    # The inputs are in the settings too: the settings do not include the data itself.
    settings = dict(inputs="log10(-t), log10(-u)", fractions=FRACTIONS, L_arr=[float(L) for L in L_arr],
                    model_params=model_params, training_params=training_params, input_norm=INPUT_NORM,
                    train_version=TRAIN_VERSION, eval_once_per_all_events_epoch=True)
    all_results = [] # One list of networks per seed
    for seed in SEEDS:
        file_name = os.path.join(RESULTS_DIR, f"scaling{ENDING}_seed{seed}.pkl")
        model_dir = os.path.join(RESULTS_DIR, f"scaling{ENDING}_models") # every trained network, as a .pt file
        saved = None
        if os.path.exists(file_name):
            saved = load_results(file_name)
        if saved is not None and saved["settings"] == settings:
            print(f"Seed {seed} is already done: {file_name}")
            results = saved["results"]
        else:
            results = scaling_one_seed(FRACTIONS, L_arr, train_data, val_data, test_data, model_params, training_params,
                                       INPUT_NORM, seed, MAX_CORES, model_dir)
            save_results(dict(settings=settings, results=results), file_name)
        print_scaling_summary(results)
        all_results.append(results)

    return


# The networks are trained in parallel processes, which on macOS start a fresh Python that imports this file.
# The guard makes sure only the original process runs main().
if __name__ == "__main__":
    main()
