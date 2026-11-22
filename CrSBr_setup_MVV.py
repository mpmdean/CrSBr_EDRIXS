"""Michel's CrSBr charge-transfer model. All energies are in eV."""

from pathlib import Path

import edrixs
import numpy as np
from edrixs import FockBasisSpec
from petsc4py import PETSc

# %% Parameters from michel.txt; real orbitals: z2, zx, yz, x2-y2, xy.
nd = 3
ten_dq = 1.5
target_gap = 2.28 # d^4L - d3 min energies with everything apart from hopping on.
hyb = np.array([3.0721, -2.03146, -2.03146, 2.97882, -1.98467])
impurity_levels = ten_dq * np.array([0.6, -0.4, -0.4, 0.6, -0.4])
bath_levels = np.zeros(5)
slater = (
    [4.0, 0.7 * 10.7771514, 0.7 * 6.7546944],
    [4.0, 0.7 * 11.5956952, 0.7 * 7.2706086,
     5.0, 0.6 * 6.5251858, 0.6 * 4.7852195, 0.6 * 2.7211923],
)
# The filled-core monopole is absorbed in the initial shell reference,
# following model_siam_2d1p's convention; F0(pd)=5 enters the intermediate state.
v_soc = (0.0353787, 0.0468088)
c_soc = 5.8
ext_B = np.array([0.0, 0.0, -0.005])  # EDRIXS uses +2 B.S: H_ex=-0.01 Sz.
om_shift = 576.3  # Arbitrary core-energy reference; XAS determines alignment.

# %% Calibrate Delta from small, unhybridized impurity/core and ligand blocks.
# https://edrixs.github.io/edrixs/stable/auto_examples/example_05_charge_transfer.html
# Retaining the filled core keeps its energy reference in both configurations.
Delta = target_gap
for calibration in range(2):  # Measure, correct once, then verify.
    emat_i, umat_i, _, _, _, _, _, block_shift = edrixs.model_siam_2d1p(
        slater=slater, impurity_levels=impurity_levels, bath_levels=bath_levels,
        hyb=np.zeros(5), Delta=Delta, nd=nd, v_soc=v_soc, c_soc=c_soc,
        om_shift=om_shift, ext_B=ext_B, on_which='spin',
    )
    d_core = np.r_[0:10, 20:26]
    emat_d = emat_i[np.ix_(d_core, d_core)]
    umat_d = umat_i[np.ix_(d_core, d_core, d_core, d_core)]
    block_energies = []
    for holes in (0, 1):
        basis_d = FockBasisSpec.from_args(10, nd + holes, 6, 6)
        Hd = edrixs.build_op(emat_d, umat_d, basis_d, backend='dense')
        e_d = edrixs.ed(Hd, num_evals=1, shift=block_shift)[0][0]
        basis_L = FockBasisSpec.from_args(10, 10 - holes)
        HL = edrixs.build_op(emat_i[10:20, 10:20], None, basis_L, backend='dense')
        e_L = edrixs.ed(HL, num_evals=1)[0][0]
        block_energies.append(e_d + e_L)
    calibrated_gap = block_energies[1] - block_energies[0]
    if calibration == 0:
        Delta += target_gap - calibrated_gap
if not np.isclose(calibrated_gap, target_gap, atol=1e-6, rtol=0):
    raise RuntimeError(f'Charge-transfer calibration failed: {calibrated_gap:g} eV')
if PETSc.COMM_WORLD.getRank() == 0:
    print(f'MVV: Delta={Delta:.8f} eV; unhybridized gap={calibrated_gap:.8f} eV',
          flush=True)
del emat_i, umat_i, emat_d, umat_d, Hd, HL

# %% Full hybridized model; no restriction on the number of ligand holes.
*problem, shift = edrixs.model_siam_2d1p(
    slater=slater, impurity_levels=impurity_levels, bath_levels=bath_levels,
    hyb=hyb, Delta=Delta, nd=nd, v_soc=v_soc, c_soc=c_soc,
    om_shift=om_shift, ext_B=ext_B, on_which='spin', sparse_U=True,
)
num_gs = 8  # Increase if the thermal-weight check in either spectrum fails.
temperature = 100.0
gaussian_fwhm_xas = 0.75  # Additional XAS Gaussian FWHM, eV (message: 0.7-0.8).
kBT = 8.617333262e-5 * temperature
thermal_tolerance = 1e-6
data_dir = Path(__file__).resolve().parent / 'data'

# %% Geometry: model coordinates (x,y,z)=(a,-c,b), a right-handed frame.
# XAS uses thin=0, alpha=0, so E is column 2 of each scattering frame.
xas_axes = np.array([
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]],  # a = x
    np.eye(3),                           # b = z
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]], # c = -y
])
q = 2**-0.5
prl_axes = np.array([
    [[q, 0, q], [q, 0, -q], [0, 1, 0]],
    [[q, 0, -q], [q, 0, q], [0, -1, 0]],
])
# PRL's in-plane local axes are rotated 45 degrees about b. In site 1,
# scattering x=a, y=b, z=c. Retain the relative site-2 orientation of PRL.
prl_to_mvv = np.array([[q, q, 0], [-q, q, 0], [0, 0, 1]])
rixs_axes = prl_to_mvv @ prl_axes

# Plain numerical metadata shared by the two NPZ outputs (no pickled objects).
model_parameters = np.r_[nd, ten_dq, target_gap, Delta, hyb, bath_levels,
                         slater[0], slater[1], v_soc, c_soc, ext_B, om_shift]
metadata = dict(
    model_parameters=model_parameters, Delta=Delta, calibrated_gap=calibrated_gap,
    nd=nd, ten_dq=ten_dq, target_gap=target_gap,
    impurity_levels=impurity_levels, bath_levels=bath_levels, hybridization=hyb,
    slater_i=slater[0], slater_n=slater[1], v_soc=v_soc, c_soc=c_soc,
    ext_B=ext_B, om_shift=om_shift, temperature=temperature,
    num_gs=num_gs, thermal_tolerance=thermal_tolerance,
    model_axes=np.array(['a', '-c', 'b']), rixs_axes=rixs_axes,
    broadening_edges=np.array([581.5, 585.0]),
    broadening_hwhm=np.array([0.3, 0.5, 1.0]),
)
