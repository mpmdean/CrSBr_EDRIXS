"""Michel's CrSBr model: a/b/c XAS. Run before MVV RIXS."""

import edrixs
import matplotlib.pyplot as plt
import numpy as np
from petsc4py import PETSc
from scipy.ndimage import gaussian_filter1d

from CrSBr_setup_MVV import (
    data_dir, gaussian_fwhm_xas, kBT, metadata, num_gs, om_shift, problem, shift,
    temperature, thermal_tolerance, xas_axes,
)

# %% Experimental energy anchor: dominant b-polarized L3 peak at 100 K.
reference = np.loadtxt(data_dir / 'expb100.dat')
window = (reference[:, 0] >= 573) & (reference[:, 0] <= 581.5)
reference_peak = reference[window, 0][np.argmax(reference[window, 1])]

# %% ED and a conservative upper bound on omitted thermal weight.
hmat_i, hmat_n, trans_ops = edrixs.get_ops(*problem, backend='petsc')
if PETSc.COMM_WORLD.getRank() == 0:
    print(f'MVV XAS: diagonalizing for {num_gs} initial states...', flush=True)
eval_i, evec_i = edrixs.ed(hmat_i, num_evals=num_gs, shift=shift)
try:
    boltzmann = np.exp(-(eval_i - eval_i.min()) / kBT)
    thermal_weights = boltzmann / boltzmann.sum()
    tail_bound = ((len(problem[2]) - len(eval_i)) * boltzmann[-1]
                  / boltzmann.sum())
    if tail_bound > thermal_tolerance:
        raise RuntimeError(f'Omitted thermal weight bound {tail_bound:.3g}; '
                           'increase num_gs in CrSBr_setup_MVV.py.')

    # Locate the raw L3 peak with constant 0.3 eV HWHM, below the L2 edge.
    pilot_energy = om_shift + np.linspace(-15, 5, 801)
    pilot = edrixs.xas(
        eval_i, evec_i, hmat_n, trans_ops, pilot_energy, gamma_c=0.3,
        thin=0.0, phi=0.0, pol_type=[('linear', 0)],
        scatter_axis=xas_axes[1], temperature=temperature,
        backend_kws={'nkryl': 200},
    )[:, 0]
    # Apply the same Gaussian before locating the peak used for alignment.
    gaussian_sigma = gaussian_fwhm_xas / np.sqrt(8 * np.log(2))
    pilot_lorentzian = pilot
    pilot = gaussian_filter1d(
        pilot_lorentzian, gaussian_sigma / (pilot_energy[1] - pilot_energy[0]),
        mode='nearest',
    )
    peak_index = np.argmax(pilot)
    if peak_index in (0, len(pilot) - 1):
        raise RuntimeError('L3 alignment peak is at the pilot-grid boundary; '
                           'extend pilot_energy in CrSBr_ED_XAS_MVV.py.')
    eshift = reference_peak - pilot_energy[peak_index]

    # Broadening thresholds are on the aligned experimental energy scale.
    incident_energy = np.linspace(570, 600, 1201)
    ominc = incident_energy - eshift
    gamma_c = np.where(incident_energy < 581.5, 0.3,
                       np.where(incident_energy < 585, 0.5, 1.0))
    spectra = []
    for label, axes in zip(('a', 'b', 'c'), xas_axes):
        if PETSc.COMM_WORLD.getRank() == 0:
            print(f'MVV XAS: calculating E || {label}...', flush=True)
        spectrum = edrixs.xas(
            eval_i, evec_i, hmat_n, trans_ops, ominc, gamma_c=gamma_c,
            thin=0.0, phi=0.0, pol_type=[('linear', 0)],
            scatter_axis=axes, temperature=temperature,
            backend_kws={'nkryl': 200},
        )
        spectra.append(spectrum[:, 0])
    xas_lorentzian = np.column_stack(spectra)  # energy x (a,b,c)
    # Convolve only the photon-energy axis, before averaging or normalization.
    xas = gaussian_filter1d(
        xas_lorentzian, gaussian_sigma / (incident_energy[1] - incident_energy[0]),
        axis=0, mode='nearest',
    )
    xas_ac = (xas[:, 0] + xas[:, 2]) / 2
finally:
    for vector in evec_i:
        vector.destroy()

# %% Save raw intensities, alignment, and physical/numerical settings.
if PETSc.COMM_WORLD.getRank() == 0:
    np.savez(
        'XAS_MVV.npz', ominc=ominc, incident_energy=incident_energy,
        xas=xas, xas_ac=xas_ac, polarizations=np.array(['a', 'b', 'c']),
        xas_lorentzian=xas_lorentzian, gaussian_fwhm_xas=gaussian_fwhm_xas,
        eval_i=eval_i, thermal_weights=thermal_weights, tail_bound=tail_bound,
        eshift=eshift, gamma_c=gamma_c, xas_axes=xas_axes,
        reference_file='expb100.dat', reference_peak=reference_peak,
        pilot_energy=pilot_energy, pilot_xas_b=pilot,
        pilot_xas_b_lorentzian=pilot_lorentzian, **metadata,
    )
    print(f'MVV XAS: energy offset={eshift:.6f} eV; '
          f'thermal tail bound={tail_bound:.3g}', flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for p, label in enumerate(('a', 'b', 'c')):
        axes[0].plot(incident_energy, xas[:, p], label=f'E || {label}',
                     linestyle='-', linewidth=2, alpha=1.0 - 0.2 * p)
    axes[0].set(title=f'MVV, {temperature:g} K', ylabel='XAS (arb. units)')

    # Display only: subtract each baseline and use ONE scale for b/ac together.
    # This keeps relative b/ac intensity; saved simulation/reference data stay raw.
    simulated = np.column_stack((xas_ac, xas[:, 1]))
    simulated -= simulated[incident_energy < 572].mean(axis=0)
    simulated /= simulated.max()
    for ax, temp in zip(axes[1:], (100, 300)):
        for p, (label, color) in enumerate((('ac', 'C0'), ('b', 'C1'))):
            ax.plot(incident_energy, simulated[:, p], color=color,
                    label=f'MVV {label}, {temperature:g} K',
                    linestyle='-', linewidth=2, alpha=1.0)
        comparisons = [np.loadtxt(data_dir / f'{label}{temp}.dat')
                       for label in ('ac', 'b')]
        baselines = [curve[curve[:, 0] < 572, 1].mean() for curve in comparisons]
        scale = max((curve[:, 1] - base).max()
                    for curve, base in zip(comparisons, baselines))
        for label, color, curve, base in zip(('ac', 'b'), ('C0', 'C1'),
                                            comparisons, baselines):
            ax.plot(curve[:, 0], (curve[:, 1] - base) / scale,
                    color=color, linestyle='-', linewidth=2, alpha=0.35,
                    label=f'{label}{temp}.dat')
        ax.set(title=f'{temp} K theory references', ylabel='Normalized XAS')
    for ax in axes:
        ax.set(xlabel='Incident energy (eV)', xlim=(570, 600))
        ax.legend(frameon=False, fontsize=6)
    fig.suptitle('Theory only: baseline removed below 572 eV; shared b/ac peak scale')
    fig.tight_layout()
    fig.savefig('XAS_MVV.pdf')
    plt.close(fig)
