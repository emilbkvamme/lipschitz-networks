# IDEA: Many of the iterations on the simulated data are going to be verys similar, so it is useful to have a script with utilities that can be imported and put together

import os
import sys
import pickle
from itertools import combinations
import numpy as np
import matplotlib
matplotlib.use("Agg") # No windows: the figures are only saved to files (also works on the cluster, without a screen)
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree
import torch

# The Utils folder (models.py, train_eval.py), found next to this file. This is only for the imports: no data, plot or
# result folders are set here. Every script or notebook sets its own (DATA_PATH, PLOT_DIR, RESULTS_DIR) and passes them in.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Utils"))

from models import LipschitzModel, UnconstrainedModel
from train_eval import (fit_many, load_model, max_cores_from_argv, limit_cores, TRAIN_VERSION, int_from_argv,
                        scaled_lr)
from plot_style import REPORT_STYLE, PANEL_SIZE

# Plot format of the report, for every script that imports these utilities
plt.rcParams.update(REPORT_STYLE)
C_NET = "tab:orange"            # the Lipschitz networks
C_UNCONSTRAINED = "#9a9893"     # the unconstrained network

#======= FOLDERS ===========
# No folders are fixed here. Each script sets its paths at the top of main(), by default relative to its own file:
#     SIM_DIR     = the Simulated folder
#     DATA_PATH   = os.path.join(SIM_DIR, "zg.npy")
#     PLOT_DIR    = os.path.join(SIM_DIR, "Plots", TEST_NAME)
#     RESULTS_DIR = os.path.join(SIM_DIR, "Results", TEST_NAME)
# and passes them to the functions below. Change them there to read the data from, or write to, somewhere else.

#======= DATA CLEANING ===========
def get_simulated_data(path_to_sim_data):
    assert os.path.exists(path_to_sim_data), f"Path {path_to_sim_data} does not exist. Please check the path."

    data_raw = np.load(path_to_sim_data)

    data, target = data_raw[:, :-1], data_raw[:, -1] # Extracting the |M|^2 values as the target, and the rest of the data as the input data
    assert data.shape[1] % 4 == 0 and data.shape[1] >= 16, f"{data.shape[1]} momentum columns: expected 4 per particle"
    return data, target

#======= THE PARTICLES ===========
# The Cartesian data has 4 columns (E, px, py, pz) per particle, in the order: incoming parton along +z, incoming parton
# along -z, the Z, then the gluons. zg.npy has 16 columns (1 gluon), zgg*.npy 20 (2 gluons), zggg.npy 24 (3 gluons).
def n_gluons(data):
    """The number of gluons of the Cartesian data (columns without the target): 16 -> 1, 20 -> 2, 24 -> 3."""
    return data.shape[1] // 4 - 3

def particles(data):
    """The momenta of every particle, (n_events, 4) each: [q1, q2, Z, g_1, ..., g_n]."""
    return [data[:, 4 * i:4 * i + 4] for i in range(data.shape[1] // 4)]

def outgoing_names(data):
    """The names of the outgoing particles: ["Z", "g"] for zg (the names of the earlier runs), else ["Z", "g1", ...]."""
    n = n_gluons(data)
    return ["Z", "g"] if n == 1 else ["Z"] + [f"g{i}" for i in range(1, n + 1)]

def drop_constant_columns(inputs):
    # In cartesian coord: the two incoming particles have px=py=0 in every event. Constant columns can be dropped
    varies = inputs.std(axis=0) > 0
    return inputs[:, varies]

def split_sim_data(inputs, target, seed=0):
    # Turning the data into split torch tensors for training
    X = torch.tensor(inputs, dtype=torch.float32)
    y = torch.tensor(target, dtype=torch.float32).reshape(-1, 1)

    # Random 60-20-20 split of the events, the same every run (fixed seed)
    n_events = len(X)
    n_train, n_val = int(0.6 * n_events), int(0.2 * n_events)
    order = torch.randperm(n_events, generator=torch.Generator().manual_seed(seed))
    train, val, test = order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]

    return (X[train], y[train]), (X[val], y[val]), (X[test], y[test])

def standardize(train_data, val_data, test_data):
    mean, std = train_data[0].mean(dim=0), train_data[0].std(dim=0)
    return [((X - mean) / std, y) for X, y in (train_data, val_data, test_data)]

def cartesian_to_pt_angles(data):
    """
    Transforming the particles in cartesian coordinates to a transverse momentum cylindrical coordinate system.
    Input:
        data: numpy array of shape (n_events, 4 n) from get_simulated_data, the n particles (q1, q2, Z, g_1, ...) in cartesian coordinates (E, px, py, pz)
    Output:
        new_data: numpy array of shape (n_events, 2 + 4 (n - 2)): E_1, E_2, then E, pT, phi, y of every outgoing
                  particle. For zg (10 columns): E_1, E_2, E_Z, pT_Z, phi_Z, y_Z, E_g, pT_g, phi_g, y_g
    Numpy, not torch: the data is still float64 here, so the logs and angles are calculated at full precision.
    """
    q1, q2, *outgoing = particles(data) # The particles in cartesian coordinates

    # Incoming partons move only along the z-axis, all information they carry is their energy
    columns = [q1[:, 0], q2[:, 0]]

    # The Z-boson and the gluons
    for p in outgoing:
        E = p[:, 0]
        pT = np.sqrt(p[:, 1]**2 + p[:, 2]**2) # sqrt(px^2 + py^2)
        phi = np.arctan2(p[:, 2], p[:, 1]) # arctan2(py, px)
        y = 0.5 * np.log((p[:, 0] + p[:, 3]) / (p[:, 0] - p[:, 3])) # 0.5 * log((E + pz) / (E - pz))
        columns += [E, pT, phi, y]

    # Stacking the new features together: one row per event, one column per variable
    new_data = np.stack(columns, axis=1)
    return new_data


def cartesian_to_logpt_angles(data, polar="rapidity"):
    """
    Like cartesian_to_pt_angles, with every input in a range of order one:
        - log(pT) instead of pT. pT spans several orders of magnitude and |M|^2 changes fastest at small pT (it grows like
          1/pT^2 there), so on a log scale the target is much smoother: a smaller slope, so a smaller L is needed.
        - every azimuthal angle phi in [-pi, pi] is replaced by the pair (cos phi, sin phi), both in [-1, 1].
          The pair together determines phi (phi = arctan2(sin, cos)), and it has no jump where phi wraps around from pi
          to -pi: two directions that are close are close in the inputs too. A single rescaled phi / pi would do
          nothing here, since the inputs are standardized anyway, and would keep the jump.
        - polar: how the direction along the beam is described.
              "rapidity":  y = 0.5 log((E + pz) / (E - pz)), as in cartesian_to_pt_angles (the default)
              "cos_theta": cos(theta) = pz / |p|, in [-1, 1]. It squeezes the forward and backward regions (large |y|)
                           together, which is where |M|^2 changes fastest (the t and u poles), so it may need a larger L.
    Input: numpy array of shape (n_events, 4 n) from get_simulated_data (n particles: q1, q2, Z, g_1, ...).
    Output: numpy array of shape (n_events, 2 + 5 (n - 2)), the columns of logpt_angles_columns(polar, n_gluons):
        E_1, E_2, then E, log_pT, cos_phi, sin_phi, <polar> of every outgoing particle. For zg (12 columns):
        E_1, E_2, E_Z, log_pT_Z, cos_phi_Z, sin_phi_Z, <polar>_Z, E_g, log_pT_g, cos_phi_g, sin_phi_g, <polar>_g
    The natural log is used; the base does not matter, the inputs are standardized.
    """
    if polar not in ("rapidity", "cos_theta"):
        raise ValueError(f"polar ({polar}) must be 'rapidity' or 'cos_theta'")
    q1, q2, *outgoing = particles(data)
    columns = [q1[:, 0], q2[:, 0]] # The incoming partons along the beam: only their energies
    for particle in outgoing: # The Z and the gluons
        E, px, py, pz = particle[:, 0], particle[:, 1], particle[:, 2], particle[:, 3]
        pT = np.sqrt(px**2 + py**2)
        if polar == "rapidity":
            along_beam = 0.5 * np.log((E + pz) / (E - pz))
        else:
            along_beam = pz / np.sqrt(pT**2 + pz**2)
        columns += [E, np.log(pT), px / pT, py / pT, along_beam] # px / pT = cos(phi), py / pT = sin(phi)
    return np.stack(columns, axis=1)

def logpt_angles_columns(polar="rapidity", n_gluons=1):
    """The column names of cartesian_to_logpt_angles(data, polar), for data with n_gluons gluons."""
    along_beam = "y" if polar == "rapidity" else "cos_theta"
    outgoing = ["Z", "g"] if n_gluons == 1 else ["Z"] + [f"g{i}" for i in range(1, n_gluons + 1)]
    return ["E_1", "E_2"] + [f"{name}_{particle}" for particle in outgoing
                             for name in ("E", "log_pT", "cos_phi", "sin_phi", along_beam)]

#======= THE INVARIANT BASIS OF ANY MULTIPLICITY: LOG s_ij ===========
# |M|^2 has its soft and collinear poles in the invariants s_ij = 2 p_i.p_j of the massless partons. On a log scale
# these poles become straight lines, as in log_tu for zg. The basis exists at every multiplicity, but has more columns
# than degrees of freedom from 2 gluons on (zgg: 6 columns, 5 degrees of freedom; zggg: 10 columns, 8).
def massless_dot2(p, k):
    """2 p.k of two massless momenta (numpy (n_events, 4)), as E_p E_k |n_p - n_k|^2 with n = p_vec / |p_vec|: the
    same as 2 (E_p E_k - p_vec.k_vec), without the cancellation of the difference where p and k are nearly collinear."""
    n_p = p[:, 1:] / np.linalg.norm(p[:, 1:], axis=1, keepdims=True)
    n_k = k[:, 1:] / np.linalg.norm(k[:, 1:], axis=1, keepdims=True)
    return p[:, 0] * k[:, 0] * ((n_p - n_k)**2).sum(axis=1)

def log_sij_pairs(data):
    """The particle pairs (i, j) of the columns of cartesian_to_log_sij: every pair of massless partons (both incoming
    partons and all gluons, not the Z, index 2), in the order of itertools.combinations."""
    partons = [i for i in range(data.shape[1] // 4) if i != 2]
    return list(combinations(partons, 2))

def cartesian_to_log_sij(data):
    """
    ln |s_ij| = ln(2 |p_i.p_j|) for every pair of massless partons (log_sij_pairs), natural log, in float64.
    For zg (3 columns, the pairs (q1 q2), (q1 g), (q2 g)): (ln s, ln -t, ln -u) in the convention of mandelstam,
    t = (q1 - g)^2 and u = (q1 - Z)^2 = (q2 - g)^2. zgg: 6 columns, zggg: 10 columns.
    """
    P = particles(data)
    return np.stack([np.log(massless_dot2(P[i], P[j])) for i, j in log_sij_pairs(data)], axis=1)

def log_sij_columns(data):
    """The column names of cartesian_to_log_sij(data): log_s_12, log_s_1g, ... (1, 2 = the incoming partons)."""
    names = ["1", "2", "Z"] + (["g"] if n_gluons(data) == 1 else [f"g{i}" for i in range(1, n_gluons(data) + 1)])
    return [f"log_s_{names[i]}{names[j]}" for i, j in log_sij_pairs(data)]

#======= THE PROPAGATOR BASIS: LOG OF EVERY PROPAGATOR INVARIANT ===========
# log_sij only has the invariants of pairs of massless partons. The quark propagators next to the Z are not among them:
# (p1 - pZ)^2 = s_gg - s_2g1 - s_2g2 for zgg is a DIFFERENCE of s_ij, and where it is much smaller than its terms (the
# Z close to a beam direction, energetic gluons) ln|M|^2 changes like s_ij / (p1 - pZ)^2 per unit of ln s_ij: slopes of
# hundreds. For zg the Z propagators are t and u themselves, which is why log_tu (and log_sij) work there.
# log_prop adds the log of every propagator invariant of the tree diagrams of q qbar -> Z + n gluons:
#     t-channel (quark line): (p1 - P_S)^2 for every subset S of the outgoing particles (not empty, not all of them)
#     gluon clusters:          P_S^2 for every subset S of the gluons with 2 or more gluons
# The ones already in log_sij (single gluons, gluon pairs) are taken from it, so log_prop = log_sij + the new ones:
# zg 3 columns (= log_sij), zgg 8 (log_sij + ln|t_1Z|, ln|t_2Z|), zggg 19. All are negative (t-channel) or positive
# (clusters) everywhere in the samples (checked), so the logs of the absolute values are smooth.
def log_prop_channels(data):
    """The (incoming parton, subset) of the new columns of cartesian_to_log_prop: ("t1", S) for (p1 - P_S)^2 and
    ("s", S) for the gluon cluster P_S^2, S a tuple of particle indices (2 = the Z, 3... = the gluons)."""
    outgoing = list(range(2, data.shape[1] // 4))
    gluons = outgoing[1:]
    channels = []
    for size in range(1, len(outgoing)):
        for S in combinations(outgoing, size):
            rest = tuple(i for i in outgoing if i not in S)
            # single gluons on either side of the quark line are -s_1g / -s_2g, already in log_sij
            if (len(S) == 1 and S[0] != 2) or (len(rest) == 1 and rest[0] != 2):
                continue
            channels.append(("t1", S))
    for size in range(3, len(gluons) + 1): # gluon pairs are s_gg, already in log_sij
        channels += [("s", S) for S in combinations(gluons, size)]
    return channels

def cartesian_to_log_prop(data):
    """log_sij plus ln|invariant| of every propagator that log_sij does not have (log_prop_channels)."""
    P = particles(data)
    minkowski = lambda a: a[:, 0]**2 - (a[:, 1:]**2).sum(axis=1)
    new = []
    for kind, S in log_prop_channels(data):
        P_S = sum(P[i] for i in S)
        new.append(minkowski(P[0] - P_S) if kind == "t1" else minkowski(P_S))
    new = np.stack(new, axis=1) if new else np.zeros((len(data), 0))
    return np.concatenate([cartesian_to_log_sij(data), np.log(np.abs(new))], axis=1)

def tangential_slopes(J, grad_theta, input_std=None):
    """
    The slope of the target in a redundant basis (more input columns than degrees of freedom, e.g. log_sij for zgg),
    for later exact-L work. The events only fill a d-dimensional surface in the k inputs, so the gradient in the inputs
    is only fixed along that surface: this is the smallest one that gives the right derivatives along it (the one in
    the tangent space), whose norm is the slope any function of the inputs must have at least.
        J: (n_events, k, d) = dx / dtheta, the inputs differentiated by d coordinates theta of the phase space
        grad_theta: (n_events, d) = d log10 |M|^2 / dtheta
        input_std: the std of every input column used by standardize (None: the slope in the physical inputs)
    Returns the l2 norm of that gradient per event, (n_events,).
    """
    if input_std is not None:
        J = J / np.asarray(input_std)[None, :, None]
    g = np.einsum("nkd,nd->nk", J, np.linalg.solve(np.einsum("nkd,nke->nde", J, J), grad_theta[..., None])[..., 0])
    return np.linalg.norm(g, axis=1)

#======= THE INVARIANT BASES: MANDELSTAM VARIABLES ===========
# At LO, |M|^2 of q qbar -> Z g depends on the momenta only through two invariants:
#     |M|^2 = C (t^2 + u^2 + 2 s m_Z^2) / (t u),   s + t + u = m_Z^2
# with s = (q1 + q2)^2, t = (q1 - g)^2, u = (q1 - Z)^2 (q1 is the parton along +z). C is the same number in every
# event (fixed couplings, checked in Sanity_check.py). So in an invariant basis the target is a known function of the
# inputs, and its Lipschitz constant can be calculated exactly instead of estimated from neighbouring events.
M_Z = 91.188 # GeV, the Z mass of the generator
M_Z2 = M_Z**2

def mandelstam(data):
    """s, t, u of every event (numpy, GeV^2) from the Cartesian data of get_simulated_data. u from the momenta too,
    not from s + t + u = m_Z^2, so it keeps its precision where |u| << s."""
    def minkowski_square(p):
        return p[:, 0]**2 - p[:, 1]**2 - p[:, 2]**2 - p[:, 3]**2
    if data.shape[1] != 16:
        raise ValueError(f"s, t, u and the bases st, log_tu are only defined for zg (16 columns), not {data.shape[1]}")
    q1, q2, Z, g = data[:, 0:4], data[:, 4:8], data[:, 8:12], data[:, 12:]
    return minkowski_square(q1 + q2), minkowski_square(q1 - g), minkowski_square(q1 - Z)

def cartesian_to_st(data):
    """The two independent invariants (s, t) in GeV^2: shape (n_events, 2). u = m_Z^2 - s - t is not an input.
    t and u both have a pole (|M|^2 ~ 1/t, 1/u), only cut off by the pT cut of the generator (pT^2 = t u / s)."""
    s, t, u = mandelstam(data)
    return np.stack([s, t], axis=1)

def cartesian_to_log_tu(data):
    """(log(-t), log(-u)), natural log: shape (n_events, 2). s = m_Z^2 - t - u. On this scale both poles of |M|^2
    become straight lines (log10 |M|^2 ~ -log10(-t) - log10(-u) + ...), so the target is nearly linear in the inputs.
    t and u enter the same way, as in |M|^2 (unlike (log s, log(-t)), where u -> 0 is hidden in a tiny difference)."""
    s, t, u = mandelstam(data)
    return np.stack([np.log(-t), np.log(-u)], axis=1)

def target_gradient_tu(t, u):
    """The analytic gradient of log10 |M|^2 with respect to (t, u), with s = m_Z^2 - t - u (GeV^-2). numpy arrays."""
    s = M_Z2 - t - u
    N = t**2 + u**2 + 2 * s * M_Z2 # dN/dt at fixed u = 2 t - 2 m_Z^2 (s changes by -dt)
    return ((2 * t - 2 * M_Z2) / N - 1 / t) / np.log(10), ((2 * u - 2 * M_Z2) / N - 1 / u) / np.log(10)

def target_gradient_st(s, t):
    """The analytic gradient of log10 |M|^2 with respect to (s, t), with u = m_Z^2 - s - t (GeV^-2). numpy arrays."""
    u = M_Z2 - s - t
    dt_, du_ = target_gradient_tu(t, u) # f(s, t) = F(t, u(s, t)): df/ds = -dF/du, df/dt = dF/dt - dF/du
    return -du_, dt_ - du_

def exact_target_slopes(basis, inputs, input_std=None):
    """
    The exact slope ||grad log10 |M|^2||_2 of the target at every event, for an invariant basis ("st" or "log_tu").
        inputs: numpy (n_events, 2), the columns of that basis (float64: in float32 u = m_Z^2 - s - t loses digits)
        input_std: the std of every input column used by standardize. Given: the slope in the standardized inputs the
                   networks see (dx_i = std_i dz_i, so df/dz_i = std_i df/dx_i), comparable with L_data and the bound L.
                   None: the slope in the physical units of the basis (GeV^-2 for st, per unit of natural log for log_tu).
    The largest value over the events is the exact Lipschitz constant (l2) of the target on the events.
    """
    if basis == "st":
        s, t = inputs[:, 0], inputs[:, 1]
        gradient = np.stack(target_gradient_st(s, t), axis=1)
    elif basis == "log_tu":
        t, u = -np.exp(inputs[:, 0]), -np.exp(inputs[:, 1])
        dt_, du_ = target_gradient_tu(t, u)
        gradient = np.stack([dt_ * t, du_ * u], axis=1) # d/dlog(-t) = t d/dt
    else:
        raise ValueError(f"exact slopes need an invariant basis ({list(EXACT_BASES)}), not {basis}")
    if input_std is not None:
        gradient = gradient * np.asarray(input_std, dtype=float)
    return np.linalg.norm(gradient, axis=1)

def exact_lipschitz_constant(basis, inputs, input_std=None, pt_min=None, n_s=2000, n_t=400):
    """
    The exact Lipschitz constant (l2) of log10 |M|^2 in an invariant basis (see exact_target_slopes for the arguments).
    Returns (L over the events, L over the whole phase space region): the region is every (s, t) with s between the
    smallest and largest s of the events and pT >= pt_min (default: the smallest pT of the events, rounded down to a
    GeV: the cut of the generator). For fixed s, pT^2 = t u / s >= pt_min^2 holds for t between the two roots of
    t^2 + (s - m_Z^2) t + pt_min^2 s = 0, so the region is scanned on a grid in s and t, denser near both pT cuts.
    The region is convex in (s, t), so the largest |grad| is the Lipschitz constant for any two points in it.
    """
    L_events = float(exact_target_slopes(basis, inputs, input_std).max())
    if basis == "st":
        s_events, t_events = inputs[:, 0], inputs[:, 1]
    else:
        t_events, u_events = -np.exp(inputs[:, 0]), -np.exp(inputs[:, 1])
        s_events = M_Z2 - t_events - u_events
    if pt_min is None:
        pt_min = np.floor(np.sqrt((t_events * (M_Z2 - s_events - t_events) / s_events).min()))
    L_region = 0.0
    edge = np.geomspace(1e-9, 1e-2, 50) # fractions of the t range next to the two cuts
    for s in np.geomspace(s_events.min(), s_events.max(), n_s):
        discriminant = (s - M_Z2)**2 - 4 * pt_min**2 * s
        if discriminant < 0: # below the threshold of pT = pt_min
            continue
        t_low, t_high = (-(s - M_Z2) - np.sqrt(discriminant)) / 2, (-(s - M_Z2) + np.sqrt(discriminant)) / 2
        t = np.concatenate([np.linspace(t_low, t_high, n_t), t_low + (t_high - t_low) * edge,
                            t_high - (t_high - t_low) * edge])
        u = M_Z2 - s - t
        grid = np.stack([np.full_like(t, s), t], axis=1) if basis == "st" else np.stack([np.log(-t), np.log(-u)], axis=1)
        L_region = max(L_region, float(exact_target_slopes(basis, grid, input_std).max()))
    return L_events, L_region

def print_exact_lipschitz(basis, inputs, input_std, L_data):
    """Prints the exact L of the target (exact_lipschitz_constant) in standardized and physical units, next to L_data."""
    L_events, L_region = exact_lipschitz_constant(basis, inputs, input_std)
    L_events_phys, L_region_phys = exact_lipschitz_constant(basis, inputs)
    unit = "GeV^-2" if basis == "st" else "per unit log"
    print(f"Exact L of log10 |M|^2 (l2, standardized): {L_events:.4g} on the events, {L_region:.4g} on the region; "
          f"L_data = {L_data:.4g} = {L_data / L_events:.3f} of the exact L on the events")
    print(f"Exact L in physical units: {L_events_phys:.4g} {unit} on the events, {L_region_phys:.4g} on the region")
    return L_events, L_region

# The bases whose target slope is known exactly (exact_target_slopes, exact_lipschitz_constant)
EXACT_BASES = ("st", "log_tu")

# The bases of the inputs the scripts can choose with --basis, as {name: function of the Cartesian data}
# The column counts are for zg (zgg, zggg in brackets). st and log_tu exist only for zg.
BASES = {
    "cartesian": lambda data: data,                                                         # E, px, py, pz (16; 12 vary) (20, 24)
    "pt_angles": cartesian_to_pt_angles,                                                    # pT, phi, y (10 columns) (14, 18)
    "logpt_cossin": lambda data: cartesian_to_logpt_angles(data, polar="rapidity"),         # log pT, cos/sin phi, y (12) (17, 22)
    "logpt_cossin_costheta": lambda data: cartesian_to_logpt_angles(data, polar="cos_theta"),  # ... cos theta (12) (17, 22)
    "st": cartesian_to_st,                                                                  # s, t (2)
    "log_tu": cartesian_to_log_tu,                                                          # log(-t), log(-u) (2)
    "log_sij": cartesian_to_log_sij,                                                        # ln s_ij of the partons (3) (6, 10)
    "log_prop": cartesian_to_log_prop,                                                      # ln |propagator invariants| (3) (8, 19)
}

def basis_from_argv(default, argv=None):
    """Reads "--basis NAME" (a key of BASES) from the command line of a script (default if it is not given)."""
    argv = sys.argv if argv is None else argv
    basis = argv[argv.index("--basis") + 1] if "--basis" in argv else default
    if basis not in BASES:
        raise ValueError(f"--basis {basis}: must be one of {list(BASES)}")
    return basis

def lipschitz_bound_estimate_of_data(X, y, n_neighbours=10, norm=1, max_cores=None):
    """ Calculating a lower limit of the Lipschitz constant of the data by calculating local slopes between local neighbourhoods of points in the data. The slopes are defined as |y_a - y_b| / ||x_a - x_b||_l between two events. The largest slope of each cluster is taken as a local Lipschitz constant. The complete Lipschitz constant of the underlying data is the L>=max(L_local)
    Inputs:
        X: torch tensor of shape (n_events, n_features)
        y: torch tensor of shape (n_events, 1)
        n_neighbours: int, number of nearest neighbours to consider for each event
        norm: the p of the p-norm for the distances: 1 (Manhattan, the default: the norm of the l1 networks), 2 (Euclidean) or np.inf (the max norm). cKDTree needs np.inf, not a string.
        max_cores: cores for the neighbour search (None: all cores). The result does not depend on it.
    Outputs:
        L: float, the estimated Lipschitz constant of the data. The maximum local slope.
    """
    X = X.numpy()
    y = y.numpy().reshape(-1, 1)

    distances, neighbours = cKDTree(X).query(X, k=n_neighbours + 1, p=norm, workers=-1 if max_cores is None else max_cores) # Extracts the 10 nearest neighbours of each event in an array [event, neighbours]

    distances, neighbours = distances[:, 1:], neighbours[:, 1:]   # The algorithm returns the event itself as its own nearest neighbour, so it mustbe omitted to avoid division by zero in the slopes.
    slopes = np.abs(y[neighbours, 0] - y) / distances                 # one row per event, one column per neighbour,  

    max_slope = float(slopes.max())
    return max_slope

#======= DATA SCANNING ===========
def used_slope(model, X, input_norm):
    """
    The slope a trained network uses at the events X, measured the way the bound of the Lipschitz networks limits it:
        input_norm "l1": |f(a) - f(b)| <= L ||a - b||_1, the same as every |df/dx_i| <= L: the largest |df/dx_i|
        input_norm "l2": |f(a) - f(b)| <= L ||a - b||_2, the same as ||grad f||_2 <= L: the length of the gradient
    Returns the largest value over the events, and the 99.9th percentile (less sensitive to a single spike of the
    unconstrained network).
    """
    X = X.clone().requires_grad_(True)
    output = model(X).sum() # Summed over the events: one backward pass then gives the gradient at every event
    gradient = torch.autograd.grad(output, X)[0] # (events, inputs)
    if input_norm == "l1":
        slopes = gradient.abs().max(dim=1).values
    elif input_norm == "l2":
        slopes = gradient.norm(dim=1)
    else:
        raise ValueError(f"input_norm ({input_norm}) must be 'l1' or 'l2'")
    slopes = slopes.numpy()
    return float(slopes.max()), float(np.percentile(slopes, 99.9))

def L_scan_sim_data(L_arr, train_data, val_data, test_data, model_params, training_params, input_norm, seed,
                    n_workers=None, max_cores=None, model_dir=None):
    """
    Running a scan of Lipschitz constants on the simulation data, for one seed: one Lipschitz network per L and one
    unconstrained network as the baseline, all trained in parallel. They all get the same data, settings and seed,
    so the only difference between them is the constraint.
    input_norm ("l1" or "l2") is the norm of the inputs the Lipschitz bound is measured in. Only the Lipschitz networks
    take it; the used slope of every network is measured in it.
    max_cores: the most cores the scan may use (None: the default of fit_many, half the cores). n_workers: an extra cap
    on the networks trained at the same time.
    model_dir: folder for the trained networks, one .pt file each (seed<seed>_L<L>.pt, seed<seed>_unconstrained.pt). A
    network already saved there with the same settings and data is loaded instead of trained. None: nothing is saved.
    Returns one dictionary per network (the Lipschitz networks in the order of L_arr, the unconstrained one last) with
    L (None for the unconstrained network), the losses per epoch, the test predictions, the trained weights, the test
    MSE and MAE, and the largest slope the network uses on the test events.
    """
    jobs = scan_jobs(L_arr, train_data, val_data, test_data, model_params, training_params, input_norm, seed, model_dir)
    print(f"Seed {seed}: training {len(jobs)} networks")
    results = fit_many(jobs, max_cores=max_cores, n_workers=n_workers)
    n_loaded = sum(result.get("loaded", False) for result in results)
    if n_loaded:
        print(f"Seed {seed}: {n_loaded} of {len(jobs)} networks loaded from {model_dir} instead of trained")
    return evaluate_scan(jobs, results, test_data, input_norm)

def scan_jobs(L_arr, train_data, val_data, test_data, model_params, training_params, input_norm, seed, model_dir=None,
              lipschitz_params=None):
    """The fit jobs of one seed of an L scan: one Lipschitz network per L, the unconstrained network last (see
    L_scan_sim_data for the arguments). lipschitz_params: extra settings of the Lipschitz networks only (e.g. n_groups
    of the GroupSort); None or {}: none, the networks (and their saved files) are the same as without the argument."""
    data = dict(trn_data=train_data, val_data=val_data, test_data=test_data)
    jobs = []
    def path(name):
        return None if model_dir is None else os.path.join(model_dir, f"seed{seed}_{name}.pt")

    for L in L_arr:
        lipschitz_kwargs = dict(**model_params, **(lipschitz_params or {}), lipschitz_bound=float(L), input_norm=input_norm)
        jobs.append(dict(model_cls=LipschitzModel, model_kwargs=lipschitz_kwargs, seed=seed, **data, **training_params,
                         model_path=path(f"L{float(L):.6g}")))
    jobs.append(dict(model_cls=UnconstrainedModel, model_kwargs=model_params, seed=seed, **data, **training_params,
                     model_path=path("unconstrained")))
    return jobs

def evaluate_scan(jobs, results, test_data, input_norm):
    """Adds L, the test MSE and MAE and the used slope to the fit results of scan_jobs (in place) and returns them."""
    y_test = test_data[1].numpy()
    for job, result in zip(jobs, results):
        model = job["model_cls"](**job["model_kwargs"]) # The trained network, rebuilt from its weights
        model.load_state_dict(result["state_dict"])

        errors = result["predictions"] - y_test # In units of the target, log10 |M|^2
        result["L"] = job["model_kwargs"].get("lipschitz_bound") # None for the unconstrained network
        result["MSE"] = float(np.mean(errors**2))
        result["MAE"] = float(np.mean(np.abs(errors)))
        result["max_slope"], result["slope_999"] = used_slope(model, test_data[0], input_norm)
    return results

def L_scan_all_seeds(L_arr, train_data, val_data, test_data, model_params, training_params, input_norm, seeds,
                     file_start, n_workers=None, max_cores=None, save_models=True):
    """
    The L scan of L_scan_sim_data for every seed. Each seed is saved as soon as it is done, to
    file_start + "_seed<seed>.pkl": a crash only loses the seed that was running. A seed that is already saved with the
    same settings is loaded instead of trained again, so more seeds can be added later without training the old ones again.
    The settings do NOT include the data itself, so every basis (or other change of the data) needs its own file_start.
    save_models: also save every trained network to the folder file_start + "_models" (see L_scan_sim_data). Those are
    checked against the data too, so a seed whose result file is gone can be rebuilt from them without training.
    Returns one list of networks per seed, as L_scan_sim_data returns them: the input of collect.
    """
    # train_version: results saved with an older training (see TRAIN_VERSION in train_eval.py) are trained again
    settings = dict(L_arr=[float(L) for L in L_arr], model_params=model_params, training_params=training_params,
                    input_norm=input_norm, train_version=TRAIN_VERSION)

    all_results = [] # One list of networks per seed
    for seed in seeds:
        file_name = f"{file_start}_seed{seed}.pkl"
        saved = None
        if os.path.exists(file_name):
            saved = load_results(file_name)
        if saved is not None and saved["settings"] == settings:
            print(f"Seed {seed} is already done: {file_name}")
            results = saved["results"]
        else:
            results = L_scan_sim_data(L_arr, train_data, val_data, test_data, model_params, training_params, input_norm,
                                      seed, n_workers=n_workers, max_cores=max_cores,
                                      model_dir=f"{file_start}_models" if save_models else None)
            save_results(dict(settings=settings, results=results), file_name)
        print_summary(results, training_params["num_epochs"])
        all_results.append(results)
    return all_results

def L_scan_seeds_in_parallel(L_arr, train_data, val_data, test_data, model_params, training_params, input_norm, seeds,
                             file_start, max_cores=None):
    """
    Like L_scan_all_seeds (the same result files, settings and network files, so the two can read each other's), but
    the networks of all seeds that are not saved yet are trained in ONE pool: with few networks per seed, several
    seeds then fill the cores. The result files of the seeds are written only when all networks are done; every
    network is saved as soon as it is trained, so a crash loses only the networks that were still training (run the
    script again: the saved networks are loaded, the others trained).
    """
    settings = dict(L_arr=[float(L) for L in L_arr], model_params=model_params, training_params=training_params,
                    input_norm=input_norm, train_version=TRAIN_VERSION)
    model_dir = f"{file_start}_models"
    done, jobs_per_seed = {}, {}
    for seed in seeds:
        file_name = f"{file_start}_seed{seed}.pkl"
        saved = load_results(file_name) if os.path.exists(file_name) else None
        if saved is not None and saved["settings"] == settings:
            print(f"Seed {seed} is already done: {file_name}")
            done[seed] = saved["results"]
        else:
            jobs_per_seed[seed] = scan_jobs(L_arr, train_data, val_data, test_data, model_params, training_params,
                                            input_norm, seed, model_dir)
    if jobs_per_seed:
        all_jobs = [job for jobs in jobs_per_seed.values() for job in jobs]
        print(f"Training {len(all_jobs)} networks of seeds {list(jobs_per_seed)} together")
        all_fits = fit_many(all_jobs, max_cores=max_cores)
        start = 0
        for seed, jobs in jobs_per_seed.items():
            results = evaluate_scan(jobs, all_fits[start:start + len(jobs)], test_data, input_norm)
            start += len(jobs)
            save_results(dict(settings=settings, results=results), f"{file_start}_seed{seed}.pkl")
            done[seed] = results
    all_results = []
    for seed in seeds:
        print(f"Seed {seed}:")
        print_summary(done[seed], training_params["num_epochs"])
        all_results.append(done[seed])
    return all_results

def training_summary(result, num_epochs):
    """
    How the training of one network went, in epochs (from 1): the epochs trained, the epoch of the best validation loss
    (whose weights the network ends with), the first epoch within 1% of the best validation loss (about where it stops
    improving), and whether the num_epochs cap ended the training instead of early stopping.
    Works for results saved before the losses had "eval_epochs" too (then one evaluation per epoch).
    """
    val_losses = np.array(result["val_losses"])
    eval_epochs = np.array(result.get("eval_epochs", np.arange(1, len(val_losses) + 1)))
    best = int(eval_epochs[np.argmin(val_losses)])
    within = int(eval_epochs[np.argmax(val_losses <= 1.01 * val_losses.min())])
    trained = int(eval_epochs[-1])
    return trained, best, within, trained >= num_epochs

def print_summary(results, num_epochs):
    """
    One line per network: the test errors, the largest slope it uses, and how the training went (see training_summary).
    """
    print(f"{'L':>8} {'MSE':>10} {'MAE':>8} {'slope':>7} {'epochs':>7} {'best':>5} {'within 1%':>10}")
    for result in results:
        name = "none" if result["L"] is None else f"{result['L']:.3g}"
        trained, best, within, capped = training_summary(result, num_epochs)
        if not capped:
            note = ""
        elif "eval_epochs" in result:
            note = "  hit the cap (best weights kept)"
        else: # Trained before the best weights were also kept at the cap
            note = "  hit the cap: last weights, not the best"
        print(f"{name:>8} {result['MSE']:10.3e} {result['MAE']:8.4f} {result['max_slope']:7.3f} "
              f"{trained:7d} {best:5d} {within:10d}{note}")

def collect(all_results, measure):
    """One measure (e.g. "MSE") of every network and seed: one row per seed, the unconstrained network in the last column."""
    values = []
    for results in all_results:
        values.append([result[measure] for result in results])
    return np.array(values)

#======= SAVE AND LOAD ===========
def save_results(results, file_name):
    os.makedirs(os.path.dirname(file_name), exist_ok=True)
    with open(file_name, "wb") as file:
        pickle.dump(results, file)
    print(f"Saved the results to {file_name}")

def load_results(file_name):
    with open(file_name, "rb") as file:
        return pickle.load(file)

def model_from_result(result, model_params, input_norm):
    """
    Rebuilds a trained network from one entry of a saved scan (the output of L_scan_sim_data), without training it.
    model_params and input_norm as given to the scan. The networks are also saved one by one as .pt files (see
    L_scan_all_seeds), which load_model (from train_eval) reads without needing the settings.
    """
    if result["L"] is None:
        model = UnconstrainedModel(**model_params)
    else:
        model = LipschitzModel(**model_params, lipschitz_bound=float(result["L"]), input_norm=input_norm)
    model.load_state_dict(result["state_dict"])
    return model.eval()

#======= DATA PLOTTING ===========
# Every plot function takes plot_dir, the folder of one test (e.g. Plots/Cartesian), so the tests do not overwrite
# each other's figures.

def save_figure(fig, plot_dir, file_name):
    # Saves the figure in plot_dir (made if it does not exist yet) and closes it, so the figures do not pile up in memory
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(os.path.join(plot_dir, file_name))
    plt.close(fig)

def plot_scan(L_ratios, values, y_label, plot_dir, file_name, show_bound=False):
    """
    One measure against L / L_data. values has one row per seed and one column per network (from collect).
    Lipschitz networks: the mean over the seeds, with the lowest and highest seed as error bar.
    Unconstrained network: a dashed line at its mean. show_bound adds the bound "slope = L" (for the used slope).
    """
    lipschitz = values[:, :-1]
    unconstrained = values[:, -1]
    mean = lipschitz.mean(axis=0)
    error = [mean - lipschitz.min(axis=0), lipschitz.max(axis=0) - mean]

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    ax.errorbar(L_ratios, mean, yerr=error, fmt="o-", color=C_NET, label="Lipschitz")
    ax.axhline(unconstrained.mean(), color=C_UNCONSTRAINED, ls="--", label="Unconstrained")
    if show_bound:
        ax.plot(L_ratios, L_ratios, color="black", ls=":", label="Bound")
    ax.axvline(1, color="black", lw=0.8) # L = L_data
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%g")) # 0.1 and 1 instead of 10^-1 and 10^0
    ax.set_xlabel(r"$L / L_\mathrm{data}$")
    ax.set_ylabel(y_label)
    if show_bound:
        # The networks follow the bound at small L and level off at large L, so the lower right corner stays free
        ax.legend(frameon=False, loc="lower right")
    else:
        ax.legend(frameon=False)
    save_figure(fig, plot_dir, file_name)

def eval_epochs(result):
    """The epoch (from 1) of every entry of result["val_losses"] (one per epoch for results saved before eval_epochs)."""
    return result.get("eval_epochs", list(range(1, len(result["val_losses"]) + 1)))

def plot_training_losses(L_ratios, results, plot_dir, file_name):
    """
    The validation loss per epoch of every network of one seed: the Lipschitz networks in shades of orange,
    from light (smallest L) to dark (largest L), the unconstrained network in grey.
    """
    shades = plt.cm.Oranges(np.linspace(0.4, 0.95, len(L_ratios)))
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for i in range(len(L_ratios)):
        label = None
        if i == 0 or i == len(L_ratios) - 1: # Only the smallest and the largest L in the legend
            label = r"$L / L_\mathrm{data}$" + f" = {L_ratios[i]:.2g}"
        ax.plot(eval_epochs(results[i]), results[i]["val_losses"], color=shades[i], label=label)
    ax.plot(eval_epochs(results[-1]), results[-1]["val_losses"], color=C_UNCONSTRAINED,
            label="Unconstrained")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE")
    ax.legend(frameon=False)
    save_figure(fig, plot_dir, file_name)

def plot_selected_fits(L_ratios, results, y_test, plot_dir, file_name):
    """
    Prediction minus truth on the test events, for the smallest L, L = L_data (the ratio closest to 1), the largest L
    and the unconstrained network of one seed, as step histograms.
    """
    selected = [0, int(np.argmin(np.abs(np.log(L_ratios)))), len(L_ratios) - 1]
    shades = plt.cm.Oranges(np.linspace(0.4, 0.95, len(selected)))
    bins = np.linspace(-1, 1, 101)

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for shade, i in zip(shades, selected):
        errors = results[i]["predictions"][:, 0] - y_test[:, 0]
        ax.hist(errors, bins=bins, histtype="step", color=shade, label=f"{L_ratios[i]:.2g}" + r" $L_\mathrm{data}$")
    errors = results[-1]["predictions"][:, 0] - y_test[:, 0]
    ax.hist(errors, bins=bins, histtype="step", color=C_UNCONSTRAINED, label="Unconstrained")
    ax.set_yscale("log")
    ax.set_xlabel(r"Prediction $-$ truth ($\log_{10}|M|^2$)")
    ax.set_ylabel("Events")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2) # Below: the histograms fill the axes
    save_figure(fig, plot_dir, file_name)

def plot_predictions(L_ratios, results, y_test, plot_dir, file_name, bins=None):
    """
    The distribution of the predicted log10 |M|^2 on the test events, with the true distribution on top: every L of
    one seed in shades of orange, from light (smallest L) to dark (largest L), the unconstrained network in grey and
    the truth dashed black. Shows which part of the true distribution the networks reach, and where they miss.
    bins: the histogram bins (None: the bins of zg below; the other datasets have other ranges of log10 |M|^2).
    """
    shades = plt.cm.Oranges(np.linspace(0.4, 0.95, len(L_ratios)))
    if bins is None:
        # The true log10 |M|^2 runs from -0.78 to 2.84, the predictions a bit further (-1.6 to 3.3): wide enough for all
        bins = np.linspace(-2, 3.5, 111)

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for i in range(len(L_ratios)):
        label = None
        if i == 0 or i == len(L_ratios) - 1: # Only the smallest and the largest L in the legend
            label = f"{L_ratios[i]:.2g}" + r" $L_\mathrm{data}$"
        ax.hist(results[i]["predictions"][:, 0], bins=bins, histtype="step", color=shades[i], label=label)
    ax.hist(results[-1]["predictions"][:, 0], bins=bins, histtype="step", color=C_UNCONSTRAINED, label="Unconstrained")
    ax.hist(y_test[:, 0], bins=bins, histtype="step", color="black", ls="--", label="Truth") # Last: on top
    ax.set_yscale("log")
    ax.set_xlabel(r"$\log_{10}|M|^2$")
    ax.set_ylabel("Events")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2) # Below, as in plot_selected_fits
    save_figure(fig, plot_dir, file_name)





