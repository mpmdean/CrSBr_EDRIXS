"""CrSBr Anderson impurity model from Sears_old_calcs/crsbr_AIM.ipynb.

All energies are in eV. Use the staged EDRIXS model/get_ops/ed interface.
The one-body matrices are in real d harmonics with interleaved spins.
"""

import edrixs
import numpy as np

# %% Atomic configuration and interaction parameters
nd = 3
norb_d = 10
norb_bath = 10
nbath = 1
v_noccu = nd + nbath * norb_d
shell_name = ('d', 'p')

info = edrixs.utils.get_atom_data('Cr', '3d', nd, edge='L3')
zeta_d_i = info['v_soc_i'][0]
zeta_d_n = info['v_soc_n'][0]
c_soc = info['c_soc']

U_dd = 4.0
U_dp = 6.0
ten_dq = 0.23
Delta = 0.0
scale_dd = 0.72
scale_dp = 0.7

F2_dd_i = info['slater_i'][1][1] * scale_dd
F4_dd_i = info['slater_i'][2][1] * scale_dd
F0_dd_i = U_dd + edrixs.get_F0('d', F2_dd_i, F4_dd_i)
F2_dd_n = info['slater_n'][1][1] * scale_dd
F4_dd_n = info['slater_n'][2][1] * scale_dd
F0_dd_n = U_dd + edrixs.get_F0('d', F2_dd_n, F4_dd_n)
F2_dp = info['slater_n'][4][1] * scale_dp
G1_dp = info['slater_n'][5][1] * scale_dp
G3_dp = info['slater_n'][6][1] * scale_dp
F0_dp = U_dp + edrixs.get_F0('dp', G1_dp, G3_dp)
slater = (
    [F0_dd_i, F2_dd_i, F4_dd_i],
    [F0_dd_n, F2_dd_n, F4_dd_n, F0_dp, F2_dp, G1_dp, G3_dp],
)

# %% Julia hopping matrix, splittings, and orbital permutation
twoferm = np.array([
    [3.201, 0, 0, 0, 0, -2.426, 0, 0, 0, 0],
    [0, 3.227, 0.0147, 0, 0, 0, -2.313, -0.15, 0, 0],
    [0, 0.0147, 2.662, 0, 0, 0, 0.159, -1.49, 0, 0],
    [0, 0, 0, 2.733, -0.041, 0, 0, 0, -1.383, -0.068],
    [0, 0, 0, -0.041, 2.733, 0, 0, 0, -0.068, -1.383],
    [-2.426, 0, 0, 0, 0, 1.573, 0, 0, 0, 0],
    [0, -2.313, 0.159, 0, 0, 0, 1.56, 0.211, 0, 0],
    [0, -0.15, -1.49, 0, 0, 0, 0.211, -0.181, 0, 0],
    [0, 0, 0, -1.383, -0.068, 0, 0, 0, 0.0096, -0.061],
    [0, 0, 0, -0.068, -1.383, 0, 0, 0, -0.061, 0.0096],
])
tendq2 = 0.27
tendq3 = -0.06
twoferm[2, 2] += tendq2
twoferm[3, 4] += tendq3
twoferm[4, 3] += tendq3

basis_change = np.array([
    [0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1],
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
])
bc = np.kron(np.eye(2), basis_change)
H_MO = bc.T @ twoferm @ bc

# The notebook ADDS ten_dq and CT offsets to the supplied orbital energies.
# Do not use the CrI3 helper: it recenters the d and ligand blocks.
crystal_field = np.diag([ten_dq, 0, 0, ten_dq, 0, 0, 0, 0, 0, 0])
E_d, E_L = edrixs.CT_imp_bath(U_dd, Delta, nd)
E_dc, E_Lc, E_p = edrixs.CT_imp_bath_core_hole(U_dd, U_dp, Delta, nd)
hopping_i_temp = H_MO + crystal_field + np.diag([E_d] * 5 + [E_L] * 5)
hopping_n_temp = H_MO + crystal_field + np.diag([E_dc] * 5 + [E_Lc] * 5)
hopping_i = np.kron(hopping_i_temp, np.eye(2)).astype(complex)
hopping_n = np.kron(hopping_n_temp, np.eye(2)).astype(complex)
trans_c2n = edrixs.tmat_c2r('d', True)
hopping_i[:10, :10] += edrixs.cb_op(edrixs.atom_hsoc('d', zeta_d_i), trans_c2n)
hopping_n[:10, :10] += edrixs.cb_op(edrixs.atom_hsoc('d', zeta_d_n), trans_c2n)

ext_B = np.array([0.0, 0.0, 0.044 / 3])
on_which = 'spin'
om_shift = 576.3
c_level = -om_shift - 5 * E_p

# %% Shared spectral settings and the notebook's two local site frames
num_gs = 2
temperature = 30
gamma_c = 0.6  # HWHM, eV
eshift = 0.56  # Alignment of computed incident energies to experiment, eV
scatter_axis = np.array([
    [2**-0.5, 0, 2**-0.5],
    [2**-0.5, 0, -2**-0.5],
    [0, 1, 0],
])
scatter_axis_at2 = np.array([
    [2**-0.5, 0, -2**-0.5],
    [2**-0.5, 0, 2**-0.5],
    [0, -1, 0],
])

# %% Model: full fixed-occupancy space, with no ligand-hole truncation
*problem, shift = edrixs.model_siam(
    shell_name, nbath, siam_type=1, v_noccu=v_noccu,
    hopping=hopping_i, hopping_n=hopping_n, c_level=c_level, c_soc=c_soc,
    slater=slater, ext_B=ext_B, on_which=on_which,
    trans_c2n=trans_c2n, sparse_U=True,
)
