# CrSBr XAS and RIXS

## Running

Requires the development build of `edrixs` 0.3.0.dev2 from conda-forge
(including the Fortran and PETSc/`petsc4py` backends), plus `numpy`,
`matplotlib`, and MPI. Create and activate the environment with:

```bash
conda create -n edrixs_env
conda activate edrixs_env
conda install -c conda-forge/label/edrixs_dev -c conda-forge edrixs=0.3.0.dev2
```

With that environment active, run from the repository directory:

```bash
cd CrSBr_EDRIXS
python CrSBr_ED_XAS_PRL.py
python CrSBr_ED_RIXS_PRL.py
# Or in parallel (recommended; the Hilbert space is large):
mpiexec -n 4 python CrSBr_ED_XAS_PRL.py
mpiexec -n 4 python CrSBr_ED_RIXS_PRL.py
```

Requires the new `model_siam` / `get_ops` / `ed` / `xas` / `rixs` interface,
PETSc/petsc4py and SLEPc/slepc4py. These scripts use the PETSc backend.
All ranks participate in solving; only rank zero writes output to the current
directory. Each run overwrites its matching PDF and NPZ files.

## Files and model parameters

- `CrSBr_setup_PRL.py`: common model and spectral parameters. The model has 13
  valence electrons in 20 spin orbitals, with the full fixed-occupancy basis.
  The notebook's `ten_dq = 0.23` is an additional shift to the supplied hopping
  matrix. The d/ligand blocks retain their original energy means, unlike the
  CrI3 helper. Atomic SOC and Slater integrals come from EDRIXS.
- `CrSBr_ED_XAS_PRL.py`: LH/LV spectra for the notebook's Cr1 frame at 45° incidence;
  saves `XAS_PRL.pdf` and `XAS_PRL.npz` (`xas`: energy × incident polarization).
- `CrSBr_ED_RIXS_PRL.py`: 15° incidence, 90° total scattering angle, LH/LV incident
  polarization, both Cr frames, summed outgoing polarizations. Saves `RIXS_PRL.pdf`
  and `RIXS_PRL.npz`. `rixs_sites` has axes site × incident energy × energy loss ×
  incident polarization (Cr1/Cr2 and LH/LV); `rixs` is the equal-weight site
  average. The default is a line spectrum at 577.4 eV, as in the notebook.
  Edit `incident_energy` to an increasing energy array to produce maps.

Both NPZ files include raw solver energies (`ominc`), aligned experimental
energies (`incident_energy = ominc + 0.56 eV`), and the initial eigenvalues
(`eval_i`). Two initial states at 30 K are used, matching the notebook's
spectral calculations; the 200-state diagonalization used for analysis is
omitted. Core and final broadenings are HWHM: 0.6 and 0.030 eV respectively.
RIXS uses 300 Krylov steps, linear-solver tolerance 1e-10, and 3000 maximum
iterations; increase these if convergence requires it.

Experimental NPZ overlays from the notebook are not required. For headless
execution, set `MPLBACKEND=Agg` before running.

## MVV calculation

The separate `CrSBr_setup_MVV.py`, `CrSBr_ED_XAS_MVV.py`, and
`CrSBr_ED_RIXS_MVV.py` implement the parameters in `michel.txt`, using
`edrixs.model_siam_2d1p`. They are direct, top-level scripts, like the PRL
calculation. Run XAS first to establish the shared experimental energy offset:

```bash
conda activate edrixs_env
mpiexec -n 4 python CrSBr_ED_XAS_MVV.py
mpiexec -n 4 python CrSBr_ED_RIXS_MVV.py
```

Serial execution with `python` also works. Outputs are `XAS_MVV.npz/pdf` and
`RIXS_MVV.npz/pdf` in the current directory; existing MVV outputs are overwritten.
RIXS reads `XAS_MVV.npz` from that directory and checks its model parameters.
The PRL files are independent.

The model retains the full 13-electron space in 20 valence spin orbitals, with
five noninteracting, degenerate ligand orbitals and diagonal hybridization.
The real-orbital order is `(z2, zx, yz, x2-y2, xy)`. The 1.5 eV cubic field is
barycenter preserving; none of the PRL hopping matrix or extra splittings is
used. Quoted F0 values are literal Slater integrals (4 eV dd, 5 eV pd), with
the 0.7 dd and 0.6 pd reductions applied only to the quoted non-monopoles.
The filled-core initial monopole is absorbed into the shell reference, as in
the EDRIXS helper; it is not added a second time to the initial Hamiltonian.
The supplied initial/intermediate d SOC values and 5.8 eV core SOC are explicit.

`Delta` is calibrated to give the stated **2.28 eV lowest-energy d4L–d3 gap**
without hybridization, including the crystal field, SOC, and exchange. Setup
uses the [EDRIXS small-block method](https://edrixs.github.io/edrixs/stable/auto_examples/example_05_charge_transfer.html):
diagonalize the d/core block at occupancies d3 and d4 with a filled core, add
the corresponding 10- and 9-electron ligand energies, correct `Delta`, and
verify the gap before constructing the full hybridized model. The helper's
`Delta` therefore differs from 2.28 eV.

Both spectra use **30 K**. `num_gs` is an explicit setup setting; each script
bounds omitted Boltzmann weight by assigning every omitted state the last
retained energy. If the bound exceeds 1e-6, increase `num_gs` and rerun XAS.
The exchange convention is assumed to be `H_ex = -0.01 S_z` eV, implemented
with EDRIXS `ext_B,z = -0.005` because its spin coupling is to `2S`.

The right-handed model coordinates are **(a, -c, b)**. XAS calculates a/b/c
polarizations and saves their a/c average separately. RIXS retains the PRL
15-degree incidence, 90-degree scattering angle, LH/LV channels, and the two
site orientations, rotating PRL's in-plane local axes by 45 degrees about b.
This identifies site 1's scattering axes with (a, b, c) and preserves PRL's
relative site-2 orientation. Outgoing polarizations are summed and sites are
averaged incoherently with equal weights. The default incident energy is
577.4 eV; an increasing `incident_energy` array produces maps.

The dominant b-polarized experimental L3 peak in `data/expb100.dat`, restricted
to 573–581.5 eV, anchors the energy scale. A constant-0.3-eV pilot calculation
locates the simulated L3 peak before alignment. One offset applies to every
polarization and RIXS. The final core HWHM is 0.3 eV below 581.5 eV, 0.5 eV
from 581.5 to below 585 eV, and 1.0 eV thereafter, evaluated on the aligned
incident-energy scale. Final-state RIXS HWHM remains 0.030 eV.

XAS additionally convolves each polarization with a Gaussian before plotting
or normalization, using `gaussian_fwhm_xas = 0.75` eV in setup. This takes the
midpoint of Michel's added 0.7–0.8 eV range and assumes that range denotes
FWHM (the message does not specify the width convention). The same Gaussian
is applied to the pilot spectrum before peak alignment. NPZ `xas` contains
both broadenings; `xas_lorentzian` retains the result before the Gaussian,
and `gaussian_fwhm_xas` records the chosen width. This Gaussian describes
the XAS photon-energy profile; the RIXS energy-loss width remains 0.030 eV HWHM.

The XAS PDF shows raw a/b/c predictions and comparisons with the supplied
100/300 K theoretical curves; experimental curves are omitted from the plot.
The experimental b-polarized peak still provides the energy anchor described
above. For display only, each comparison curve's
mean below 572 eV is subtracted and each b/ac pair uses a shared peak scale.
The comparison treats `ac` as the a/c average; no physical parameters or
polarization-dependent shifts are fitted. These reference temperatures differ
from the 30 K prediction. Original data are preserved. The pole lists and XLD
files are not used to infer unspecified thermal weights or sign conventions.

NPZ outputs contain raw spectra, raw/aligned photon energies, eigenvalues,
thermal weights and their tail bound, model parameters, axes, and broadening.
XAS has axes energy × (a,b,c); RIXS retains the PRL axes site × incident
energy × energy loss × (LH,LV), with the site average saved as `rixs`.
