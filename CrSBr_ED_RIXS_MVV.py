"""Michel's CrSBr model: LH/LV RIXS, using alignment from XAS_MVV.npz."""

import edrixs
import matplotlib.pyplot as plt
import numpy as np
from petsc4py import PETSc

from CrSBr_setup_MVV import (
    kBT, metadata, model_parameters, num_gs, problem, rixs_axes,
    shift, temperature, thermal_tolerance,
)

# %% Run XAS first so both calculations use the same experimental energy scale.
with np.load('XAS_MVV.npz') as xas_data:
    if (not np.allclose(xas_data['model_parameters'], model_parameters,
                        atol=1e-10, rtol=0)
            or float(xas_data['temperature']) != temperature):
        raise ValueError('Model changed: rerun CrSBr_ED_XAS_MVV.py first.')
    eshift = float(xas_data['eshift'])

# %% RIXS mesh and geometry, matching the PRL measurement settings.
incident_energy = np.array([577.4])  # Extend to an increasing array for maps.
ominc = incident_energy - eshift
eloss = np.linspace(-1, 3.4, 800)
gamma_c = np.where(incident_energy < 581.5, 0.3,
                   np.where(incident_energy < 585, 0.5, 1.0))
gamma_f = 0.030
thin = np.deg2rad(15)
thout = np.deg2rad(75)
phi = 0.0
poltype = [('linear', pin, 'linear', pout)
           for pin in (0, np.pi / 2) for pout in (0, np.pi / 2)]
backend_kws = {'nkryl': 300, 'linsys_tol': 1e-10, 'linsys_maxiter': 3000}

# %% ED, thermal completeness, and the two site orientations.
hmat_i, hmat_n, trans_ops = edrixs.get_ops(*problem, backend='petsc')
if PETSc.COMM_WORLD.getRank() == 0:
    print(f'MVV RIXS: diagonalizing for {num_gs} initial states...', flush=True)
eval_i, evec_i = edrixs.ed(hmat_i, num_evals=num_gs, shift=shift)
site_spectra = []
try:
    boltzmann = np.exp(-(eval_i - eval_i.min()) / kBT)
    thermal_weights = boltzmann / boltzmann.sum()
    tail_bound = ((len(problem[2]) - len(eval_i)) * boltzmann[-1]
                  / boltzmann.sum())
    if tail_bound > thermal_tolerance:
        raise RuntimeError(f'Omitted thermal weight bound {tail_bound:.3g}; '
                           'increase num_gs in CrSBr_setup_MVV.py.')
    for site, axes in enumerate(rixs_axes, start=1):
        if PETSc.COMM_WORLD.getRank() == 0:
            print(f'MVV RIXS: calculating site {site}/2...', flush=True)
        spectrum = edrixs.rixs(
            eval_i, evec_i, hmat_i, hmat_n, trans_ops, ominc, eloss,
            gamma_c=gamma_c, gamma_f=gamma_f, thin=thin, thout=thout,
            phi=phi, pol_type=poltype, temperature=temperature,
            scatter_axis=axes, backend_kws=backend_kws,
        )
        resolved = spectrum.reshape(len(ominc), len(eloss), 2, 2)
        site_spectra.append(resolved.sum(axis=-1))
finally:
    for vector in evec_i:
        vector.destroy()

# %% Save individual sites and the equal-weight incoherent site average.
if PETSc.COMM_WORLD.getRank() == 0:
    rixs_sites = np.stack(site_spectra)
    rixs = rixs_sites.mean(axis=0)
    np.savez(
        'RIXS_MVV.npz', ominc=ominc, incident_energy=incident_energy,
        eloss=eloss, rixs_sites=rixs_sites, rixs=rixs,
        polarizations=np.array(['LH', 'LV']), eval_i=eval_i,
        thermal_weights=thermal_weights, tail_bound=tail_bound,
        eshift=eshift, gamma_c=gamma_c, gamma_f=gamma_f,
        thin=thin, thout=thout, phi=phi, **metadata,
    )
    if len(incident_energy) == 1:
        fig, ax = plt.subplots()
        for p, label in enumerate(('LH', 'LV')):
            ax.plot(eloss, rixs[0, :, p], label=label)
        ax.set(xlabel='Energy loss (eV)', ylabel='RIXS (arb. units)',
               title=f'MVV, {temperature:g} K, {incident_energy[0]:g} eV, site average',
               xlim=(-0.2, 3.4))
        ax.legend(frameon=False)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
        for p, (ax, label) in enumerate(zip(axes, ('LH', 'LV'))):
            mesh = ax.pcolormesh(incident_energy, eloss, rixs[:, :, p].T,
                                 shading='auto', vmin=0)
            ax.set(xlabel='Incident energy (eV)',
                   title=f'MVV, {temperature:g} K, {label}', ylim=(-0.2, 3.4))
            fig.colorbar(mesh, ax=ax, label='RIXS (arb. units)')
        axes[0].set_ylabel('Energy loss (eV)')
    fig.tight_layout()
    fig.savefig('RIXS_MVV.pdf')
    plt.close(fig)
