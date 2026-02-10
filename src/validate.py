"""Utility functions for checking amine structures.

Currently this module exposes a single predicate, :func:`is_tertiary_amine`,
which inspects the connectivity of a SMILES string to determine whether it
contains a tertiary amine nitrogen (i.e. an sp³ nitrogen bonded to three
carbon atoms).  This is a simplistic structural check and may not catch
all edge cases (e.g. protonated amines or certain heterocycles), but it
suffices for the purposes of the dashboard where users are expected
to enter neutral tertiary amine structures.
"""

from __future__ import annotations

from rdkit import Chem


def is_tertiary_amine(smiles: str) -> bool:
    """Return True if the SMILES contains a tertiary amine nitrogen.

    A nitrogen is considered tertiary if it is bonded to exactly three
    carbon atoms.  The check ignores aromaticity and ring membership;
    therefore aromatic tertiary amines (e.g. dimethylaniline) will also
    return True.  Protonated amines (quaternary ammonium) and primary
    or secondary amines will return False.

    Parameters
    ----------
    smiles : str
        Input SMILES string.

    Returns
    -------
    bool
        Whether the molecule contains at least one tertiary amine.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N":
            continue
        neighbors = atom.GetNeighbors()
        if len(neighbors) != 3:
            continue
        # All three neighbors must be carbon
        if all(nbr.GetSymbol() == "C" for nbr in neighbors):
            return True
    return False