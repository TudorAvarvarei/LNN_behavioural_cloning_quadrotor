# -*- coding: utf-8 -*-
"""
File: normalization_limits.py

Purpose:
    Contains recurrent constants that are used throughout the files for consistency purposes. It contains normally variables from the datasets that are difficult to be processed normally due to the size of the dataset and refer to simulator constants and normalisation upper and lower limits.

Key Functionality:
    - Saves constants to be reused throughout the calculations.
    - Supports Bebop-specific normalization profiles and dataset-driven limit computation.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

_BEBOP1_MIN = {
    'dx': -7.08528922e+00,
    'dy': -7.04967721e+00,
    'dz': -5.81295321e+00,
    'vx': -4.70970619e+00,
    'vy': -4.78749992e+00,
    'vz': -2.32903691e+00,
    'phi': -1.38556128e+00,
    'theta': -1.32969594e+00,
    'psi': -4.10490676e+00,
    'p': -1.56213680e+01,
    'q': -1.09344636e+01,
    'r': -4.31710720e+00,
    'Mx_ext': -3.99990950e-02,
    'My_ext': -3.99979472e-02,
    'Mz_ext': -9.99980775e-03,
    'omega_min': 5.00000000e+03,
    'distance_error': 0.0,
    'attitude_error': 0.0,
}

_BEBOP1_MAX = {
    'dx': 6.94915898e+00,
    'dy': 7.00480089e+00,
    'dz': 5.66367014e+00,
    'vx': 4.73818446e+00,
    'vy': 4.79300936e+00,
    'vz': 2.19937277e+00,
    'phi': 1.32117585e+00,
    'theta': 1.39802603e+00,
    'psi': 4.10320250e+00,
    'p': 1.26680307e+01,
    'q': 1.00665052e+01,
    'r': 4.38410885e+00,
    'Mx_ext': 3.99996276e-02,
    'My_ext': 3.99993403e-02,
    'Mz_ext': 9.99977873e-03,
    'omega_max': 1.00000000e+04,
    'distance_error': 7.410003182390156,
    'attitude_error': 4.169492767070163,
}

# Wrong values for Bebop 2 dataset hover_dataset_bebop2_tau_0.06.npz
# _BEBOP2_MIN = {
#     'dx': -7.07128185,
#     'dy': -7.05328296,
#     'dz': -5.56019598,
#     'vx': -4.62598611,
#     'vy': -5.77716991,
#     'vz': -3.09426852,
#     'phi': -1.14116707,
#     'theta': -1.39626251,
#     'psi': -3.95168293,
#     'p': -9.31929447,
#     'q': -10.51657543,
#     'r': -3.89352471,
#     'Mx_ext': -0.03999910,
#     'My_ext': -0.03999795,
#     'Mz_ext': -0.00999981,
#     'omega_min': 5000.01181729,
# }

# _BEBOP2_MAX = {
#     'dx': 6.99678094,
#     'dy': 7.01479211,
#     'dz': 5.54890019,
#     'vx': 4.70332355,
#     'vy': 5.89205006,
#     'vz': 3.25420151,
#     'phi': 1.36113735,
#     'theta': 1.21683973,
#     'psi': 3.90837686,
#     'p': 9.65025755,
#     'q': 10.82619475,
#     'r': 4.01194751,
#     'Mx_ext': 0.03999963,
#     'My_ext': 0.03999934,
#     'Mz_ext': 0.00999978,
#     'omega_max': 10000.00003220,
# }

# Good values for Bebop 2 dataset hover_dataset_bebop2_tau_0.06.npz
# _BEBOP2_MIN = {
#     'dx': -7.07153780,
#     'dy': -7.05284256,
#     'dz': -5.56030491,
#     'vx': -4.63237996,
#     'vy': -4.66044117,
#     'vz': -1.65918198,
#     'phi': -1.14164557,
#     'theta': -0.99209529,
#     'psi': -3.95187639,
#     'p': -9.32495591,
#     'q': -9.22844874,
#     'r': -3.88378675,
#     'Mx_ext': -0.03999910,
#     'My_ext': -0.03999795,
#     'Mz_ext': -0.00999981,
#     'omega_min': 5000.01181729,
# }

# _BEBOP2_MAX = {
#     'dx': 6.99718001,
#     'dy': 7.01489217,
#     'dz': 5.54857129,
#     'vx': 4.61399152,
#     'vy': 4.73603565,
#     'vz': 1.83613092,
#     'phi': 1.05933083,
#     'theta': 1.14382555,
#     'psi': 3.90809746,
#     'p': 9.40760500,
#     'q': 8.90656303,
#     'r': 4.01474406,
#     'Mx_ext': 0.03999963,
#     'My_ext': 0.03999934,
#     'Mz_ext': 0.00999978,
#     'omega_max': 9999.99372531,
# }

# Good values for Bebop 2 dataset hover_dataset_bebop2_tau_0.06_corrected_sign.npz
_BEBOP2_MIN = {
    'dx': -7.00846786,
    'dy': -7.04487523,
    'dz': -5.51240056,
    'vx': -4.65852117,
    'vy': -4.66686283,
    'vz': -1.66382354,
    'phi': -1.13790629,
    'theta': -0.89971975,
    'psi': -3.89832983,
    'p': -10.91844688,
    'q': -10.48615802,
    'r': -3.85880454,
    'Mx_ext': -0.03999910,
    'My_ext': -0.03999795,
    'Mz_ext': -0.00999981,
    'omega_min': 5000.01181729,
}

_BEBOP2_MAX = { 
    'dx': 7.03169124, 
    'dy': 6.99817387, 
    'dz': 5.45730610, 
    'vx': 4.67633184, 
    'vy': 4.72020803, 
    'vz': 1.87002072, 
    'phi': 1.16523731, 
    'theta': 1.06588589, 
    'psi': 3.90223077, 
    'p': 10.67568340, 
    'q': 9.63232148, 
    'r': 4.00116605, 
    'Mx_ext': 0.03999963, 
    'My_ext': 0.03999934, 
    'Mz_ext': 0.00999978, 
    'omega_max': 9999.99348975
}

# Values for Bebop 2 dataset hover_dataset_bebop2_tau_0.03.npz
# _BEBOP2_MIN = {
#     'dx': -6.96744555,
#     'dy': -7.04052501,
#     'dz': -5.51240056,
#     'vx': -6.44774352,
#     'vy': -5.48342527,
#     'vz': -3.11553576,
#     'phi': -1.36970327,
#     'theta': -0.95853628,
#     'psi': -3.79619307,
#     'p': -11.60305509,
#     'q': -12.67025273,
#     'r': -3.82729624,
#     'Mx_ext': -0.03999910,
#     'My_ext': -0.03999795,
#     'Mz_ext': -0.00999981,
#     'omega_min': 5000.01181729,
# }

# _BEBOP2_MAX = {
#     'dx': 7.01908439,
#     'dy': 6.99986305,
#     'dz': 5.42546494,
#     'vx': 4.60531997,
#     'vy': 4.74213529,
#     'vz': 3.84449264,
#     'phi': 1.12346143,
#     'theta': 1.09485112,
#     'psi': 3.86395705,
#     'p': 11.12088733,
#     'q': 13.11717113,
#     'r': 4.03790416,
#     'Mx_ext': 0.03999963,
#     'My_ext': 0.03999934,
#     'Mz_ext': 0.00999978,
#     'omega_max': 9999.99999382,
# }

# Values for Bebop 2 dataset hover_dataset_bebop2_tau_0.01.npz
# _BEBOP2_MIN = {
#     'dx': -6.99057068,
#     'dy': -7.01238574,
#     'dz': -5.51240056,
#     'vx': -4.64494613,
#     'vy': -4.67205432,
#     'vz': -1.69694665,
#     'phi': -1.35086408,
#     'theta': -1.01096723,
#     'psi': -3.77004449,
#     'p': -13.09012506,
#     'q': -12.19801310,
#     'r': -3.89951527,
#     'Mx_ext': -0.03999910,
#     'My_ext': -0.03999795,
#     'Mz_ext': -0.00999981,
#     'omega_min': 5000.01181729,
# }

# _BEBOP2_MAX = {
#     'dx': 7.04740650,
#     'dy': 6.98515982,
#     'dz': 5.38788487,
#     'vx': 4.68007527,
#     'vy': 4.70767719,
#     'vz': 2.08573651,
#     'phi': 1.28613548,
#     'theta': 1.04965066,
#     'psi': 3.81813365,
#     'p': 12.07695084,
#     'q': 12.70752101,
#     'r': 4.00183560,
#     'Mx_ext': 0.03999963,
#     'My_ext': 0.03999934,
#     'Mz_ext': 0.00999978,
#     'omega_max': 9999.99485303,
# }

def normalize_bebop_model_name(model_name: Optional[str]) -> str:
    if model_name is None:
        return 'bebop1'
    normalized = str(model_name).strip().lower().replace(' ', '').replace('_', '')
    if normalized in {'bebop1', 'bebop11', 'parrotbebop1'}:
        return 'bebop1'
    if normalized in {'bebop2', 'bebop21', 'parrotbebop2'}:
        return 'bebop2'
    raise ValueError(f"Unsupported bebop model '{model_name}'. Expected 'bebop1' or 'bebop2'.")


def compute_normalization_limits_from_dataset(dataset_path: str, input_labels=None) -> dict:
    """Compute min/max normalization bounds directly from a .npz dataset."""
    if input_labels is None:
        input_labels = []

    dataset_path = os.path.abspath(dataset_path)
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with np.load(dataset_path) as dataset:
        global_min = {}
        global_max = {}

        for key in input_labels:
            if key in {'t', 'dt'}:
                global_min[key] = 0.0
                global_max[key] = 1.0
                continue

            if key in {'omega'}:
                omega_values = np.asarray(dataset[key]).reshape(-1)
                if omega_values.size:
                    global_min['omega_min'] = float(np.min(omega_values))
                    global_max['omega_max'] = float(np.max(omega_values))
                continue

            if key in dataset.files:
                values = np.asarray(dataset[key])
                values = values.reshape(-1)
                if values.size:
                    global_min[key] = float(np.min(values))
                    global_max[key] = float(np.max(values))
                continue

            if key in {'distance_error'} and {'dx', 'dy', 'dz'}.issubset(dataset.files):
                dx = np.asarray(dataset['dx']).reshape(-1)
                dy = np.asarray(dataset['dy']).reshape(-1)
                dz = np.asarray(dataset['dz']).reshape(-1)
                values = np.sqrt(dx**2 + dy**2 + dz**2)
                global_min[key] = float(np.min(values))
                global_max[key] = float(np.max(values))
                continue

            if key in {'attitude_error'} and {'phi', 'theta', 'psi'}.issubset(dataset.files):
                phi = np.asarray(dataset['phi']).reshape(-1)
                theta = np.asarray(dataset['theta']).reshape(-1)
                psi = np.asarray(dataset['psi']).reshape(-1)
                values = np.sqrt(phi**2 + theta**2 + psi**2)
                global_min[key] = float(np.min(values))
                global_max[key] = float(np.max(values))

    if not global_min and not global_max:
        raise ValueError(f"Unable to derive normalization limits from dataset: {dataset_path}")

    return {'GLOBAL_MIN': global_min, 'GLOBAL_MAX': global_max}


def get_normalization_limits(model_name: Optional[str] = None, dataset_path: Optional[str] = None, input_labels=None) -> dict:
    """Return normalization limits for the selected Bebop profile.

    The current training pipeline uses the fixed GLOBAL_MIN/GLOBAL_MAX values from this file.
    Both Bebop 1 and Bebop 2 resolve to those same bounds unless you explicitly replace them
    with a different profile in the future.
    """
    output = normalize_bebop_model_name(model_name)
    if output == "bebop1":
        GLOBAL_MIN = dict(_BEBOP1_MIN)
        GLOBAL_MAX = dict(_BEBOP1_MAX)
    elif output == "bebop2":
        GLOBAL_MIN = dict(_BEBOP2_MIN)
        GLOBAL_MAX = dict(_BEBOP2_MAX)
    return {'GLOBAL_MIN': dict(GLOBAL_MIN), 'GLOBAL_MAX': dict(GLOBAL_MAX)}


G = torch.tensor(9.81, dtype=torch.float32)
MASS = torch.tensor(0.389, dtype=torch.float32)
IXX = torch.tensor(0.000906, dtype=torch.float32)
IYY = torch.tensor(0.001242, dtype=torch.float32)
IZZ = torch.tensor(0.002054, dtype=torch.float32)
KX = torch.tensor(1.07933887e-05, dtype=torch.float32)
KY = torch.tensor(9.65250793e-06, dtype=torch.float32)
KZ = torch.tensor(2.7862899e-05, dtype=torch.float32)
KOMEGA = torch.tensor(4.36301076e-08, dtype=torch.float32)
KH = torch.tensor(0.06255013, dtype=torch.float32)
KP = torch.tensor(1.4119331e-09, dtype=torch.float32)
KPV = torch.tensor(-0.00797102, dtype=torch.float32)
KQ = torch.tensor(1.21601884e-09, dtype=torch.float32)
KQV = torch.tensor(0.01292637, dtype=torch.float32)
KR1 = torch.tensor(2.57035545e-06, dtype=torch.float32)
KR2 = torch.tensor(4.10923364e-07, dtype=torch.float32)
KRR = torch.tensor(0.00081293, dtype=torch.float32)
OMEGA_MAX = torch.tensor(1.00000000e+04, dtype=torch.float32)
OMEGA_MIN = torch.tensor(5.00000000e+03, dtype=torch.float32)
TAU = torch.tensor(0.06, dtype=torch.float32)