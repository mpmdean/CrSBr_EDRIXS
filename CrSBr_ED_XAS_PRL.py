"""Ground-state ED and LH/LV XAS for CrSBr; run in edrixs_env, optionally MPI."""

import edrixs
import matplotlib.pyplot as plt
import numpy as np
from petsc4py import PETSc

from CrSBr_setup_PRL import (
    eshift, gamma_c, num_gs, om_shift, problem, scatter_axis, shift, temperature,
)

# %% Operators and ED: only the thermally populated states are needed.
hmat_i, hmat_n, trans_ops = edrixs.get_ops(*problem, backend='petsc')
eval_i, evec_i = edrixs.ed(hmat_i, num_evals=num_gs, shift=shift)

# %% XAS: notebook geometry and energy mesh
ominc_xas = om_shift + np.linspace(-2, 14, 100)
thin = np.deg2rad(45)
phi = 0.0
poltype_xas = [('linear', 0), ('linear', np.pi / 2)]  # LH, LV
try:
    xas = edrixs.xas(
        eval_i, evec_i, hmat_n, trans_ops, ominc_xas,
        gamma_c=gamma_c, thin=thin, phi=phi, pol_type=poltype_xas,
        temperature=temperature, scatter_axis=scatter_axis,
        backend_kws={'nkryl': 200},
    )
finally:
    for vector in evec_i:
        vector.destroy()

# %% Save numerical results and figure on rank zero.
if PETSc.COMM_WORLD.getRank() == 0:
    np.savez(
        'XAS_PRL.npz', ominc=ominc_xas, incident_energy=ominc_xas + eshift,
        xas=xas, polarizations=np.array(['LH', 'LV']), eval_i=eval_i,
        eshift=eshift, temperature=temperature, gamma_c=gamma_c,
    )
    fig, ax = plt.subplots()
    ax.plot(ominc_xas + eshift, xas[:, 0], color='C3', label='Simulation, LH')
    ax.plot(ominc_xas + eshift, xas[:, 1], 'k--', label='Simulation, LV')
    ax.axvline(577.4, color='k', ls=':', lw=0.8)
    ax.set(xlabel='Incident energy (eV)', ylabel='XAS (arb. units)',
           title='AIM for CrSBr')
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig('XAS_PRL.pdf')
    plt.close(fig)
