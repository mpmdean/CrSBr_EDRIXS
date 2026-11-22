"""CrSBr RIXS for LH/LV and both Cr sites using the staged EDRIXS interface."""

import edrixs
import matplotlib.pyplot as plt
import numpy as np
from petsc4py import PETSc

from CrSBr_setup_PRL import (
    eshift, gamma_c, num_gs, problem, scatter_axis, scatter_axis_at2,
    shift, temperature,
)

# %% Operators and ED
hmat_i, hmat_n, trans_ops = edrixs.get_ops(*problem, backend='petsc')
eval_i, evec_i = edrixs.ed(hmat_i, num_evals=num_gs, shift=shift)

# %% RIXS: notebook defaults. Extend incident_energy to calculate a map.
incident_energy = np.array([577.4])  # Experimental energy scale, eV
ominc_rixs = incident_energy - eshift
eloss = np.linspace(-1, 3.4, 800)
gamma_f = 0.030  # Final-state HWHM, eV
thin = np.deg2rad(15)
thout = np.deg2rad(90) - thin
phi = 0.0
# LH->LH, LH->LV, LV->LH, LV->LV; sum outgoing polarizations below.
poltype_rixs = [
    ('linear', pin, 'linear', pout)
    for pin in (0, np.pi / 2) for pout in (0, np.pi / 2)
]
backend_kws = {'nkryl': 300, 'linsys_tol': 1e-10, 'linsys_maxiter': 3000}
site_spectra = []
try:
    for axes in (scatter_axis, scatter_axis_at2):
        rixs = edrixs.rixs(
            eval_i, evec_i, hmat_i, hmat_n, trans_ops, ominc_rixs, eloss,
            gamma_c=gamma_c, gamma_f=gamma_f, thin=thin, thout=thout,
            phi=phi, pol_type=poltype_rixs, temperature=temperature,
            scatter_axis=axes, backend_kws=backend_kws,
        )
        resolved = rixs.reshape(len(ominc_rixs), len(eloss), 2, 2)
        site_spectra.append(resolved.sum(axis=-1))
finally:
    for vector in evec_i:
        vector.destroy()

# %% Save individual sites and their equal-weight, incoherent average.
if PETSc.COMM_WORLD.getRank() == 0:
    rixs_sites = np.stack(site_spectra)
    rixs_average = rixs_sites.mean(axis=0)
    np.savez(
        'RIXS_PRL.npz', ominc=ominc_rixs, incident_energy=incident_energy,
        eloss=eloss, rixs_sites=rixs_sites, rixs=rixs_average,
        polarizations=np.array(['LH', 'LV']), eval_i=eval_i,
        eshift=eshift, temperature=temperature, gamma_c=gamma_c,
        gamma_f=gamma_f,
    )
    if len(incident_energy) == 1:
        fig, ax = plt.subplots()
        for p, label in enumerate(('LH', 'LV')):
            ax.plot(eloss, rixs_average[0, :, p], label=label)
        ax.set(xlabel='Energy loss (eV)', ylabel='RIXS (arb. units)',
               title=f'CrSBr, {incident_energy[0]:g} eV, site average',
               xlim=(-0.2, 3.4))
        ax.legend(frameon=False)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
        for p, (ax, label) in enumerate(zip(axes, ('LH', 'LV'))):
            mesh = ax.pcolormesh(incident_energy, eloss, rixs_average[:, :, p].T,
                                 shading='auto', vmin=0)
            ax.set(xlabel='Incident energy (eV)', title=f'CrSBr, {label}, site average',
                   ylim=(-0.2, 3.4))
            fig.colorbar(mesh, ax=ax, label='RIXS (arb. units)')
        axes[0].set_ylabel('Energy loss (eV)')
    fig.tight_layout()
    fig.savefig('RIXS_PRL.pdf')
    plt.close(fig)
