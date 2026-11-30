"""Local copy of ``restrict_fock_basis`` from EDRIXS PR #422.

https://github.com/EDRIXS/edrixs/pull/422

Remove this file and import from ``edrixs`` once the PR is released.
"""

from operator import index as _index

from edrixs.fock_basis import FockBasis, FockBinByN

__all__ = ['restrict_fock_basis']


def restrict_fock_basis(basis, orbitals, min_electrons=0, max_electrons=None):
    """Keep states whose occupation of selected spin-orbitals lies in a range.

    Parameters
    ----------
    basis : FockBasis or FockBinByN
        Realized basis to filter. The input is left unchanged.
    orbitals : iterable of int
        Zero-based spin-orbital indices. Duplicate indices count only once.
    min_electrons : int, optional
        Minimum occupation of the selected orbitals. Default is zero.
    max_electrons : int or None, optional
        Maximum occupation of the selected orbitals. ``None`` (the default)
        means the number of distinct selected orbitals. The bounds must
        satisfy ``0 <= min_electrons <= max_electrons <= len(set(orbitals))``.

    Returns
    -------
    FockBasis
        Explicit basis in the original state order, with the same ``norbs``
        and ``spec=None``. If no states qualify, the basis is empty.

    Notes
    -----
    All input states are scanned, including for an implicit combinadic basis.
    Only retained states are materialized in the returned basis.

    Examples
    --------
    For ten impurity spin-orbitals followed by ten ligand spin-orbitals,
    retain at most two ligand holes in a 13-electron basis:

    >>> basis = get_fock_basis_combinadic(20, 13)
    >>> restricted = restrict_fock_basis(basis, range(10, 20), 8)
    >>> len(restricted)
    13560

    Equivalently, allow at most five impurity electrons:

    >>> len(restrict_fock_basis(basis, range(10), max_electrons=5))
    13560
    """
    if not isinstance(basis, (FockBasis, FockBinByN)):
        raise TypeError("basis must be a realized FockBasis or FockBinByN")

    mask = 0
    for orbital in orbitals:
        orbital = _index(orbital)
        if not 0 <= orbital < basis.norbs:
            raise ValueError("orbital indices must be between 0 and basis.norbs - 1")
        mask |= 1 << orbital
    nselected = mask.bit_count()

    min_electrons = _index(min_electrons)
    max_electrons = nselected if max_electrons is None else _index(max_electrons)
    if not 0 <= min_electrons <= max_electrons <= nselected:
        raise ValueError(
            "electron bounds must satisfy 0 <= min_electrons <= max_electrons "
            "<= number of selected orbitals"
        )

    if isinstance(basis, FockBasis):
        states = basis.basis_int
    else:
        states = (basis.decode(position) for position in range(len(basis)))
    return FockBasis(
        (state for state in states
         if min_electrons <= (state & mask).bit_count() <= max_electrons),
        basis.norbs,
    )
