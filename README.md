# CrSBr XAS and RIXS

The structure follows `../CrI3_EDRIXS`. Material parameters, hopping matrix,
orbital permutation, magnetic field, geometries, and spectral meshes follow
`../Sears_old_calcs/crsbr_AIM.ipynb`. State analysis is omitted.

```bash
conda activate edrixs_env
cd CrSBr_EDRIXS
python CrSBr_ED_XAS.py
python CrSBr_ED_RIXS.py
# Alternatively, run each calculation with MPI:
mpiexec -n 4 python CrSBr_ED_XAS.py
mpiexec -n 4 python CrSBr_ED_RIXS.py
```

Requires the new `model_siam` / `get_ops` / `ed` / `xas` / `rixs` interface,
PETSc/petsc4py and SLEPc/slepc4py. These scripts use the PETSc backend.
All ranks participate in solving; only rank zero writes output to the current
directory. Each run overwrites its matching PDF and NPZ files.

- `CrSBr_setup.py`: common model and spectral parameters. The model has 13
  valence electrons in 20 spin orbitals, with the full fixed-occupancy basis.
  The notebook's `ten_dq = 0.23` is an additional shift to the supplied hopping
  matrix. The d/ligand blocks retain their original energy means, unlike the
  CrI3 helper. Atomic SOC and Slater integrals come from EDRIXS.
- `CrSBr_ED_XAS.py`: LH/LV spectra for the notebook's Cr1 frame at 45° incidence;
  saves `XAS.pdf` and `XAS.npz` (`xas`: energy × incident polarization).
- `CrSBr_ED_RIXS.py`: 15° incidence, 90° total scattering angle, LH/LV incident
  polarization, both Cr frames, summed outgoing polarizations. Saves `RIXS.pdf`
  and `RIXS.npz`. `rixs_sites` has axes site × incident energy × energy loss ×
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
