"""Similarity utilities for CO₂ absorption dashboard.

This module implements a simple wrapper around RDKit's Tanimoto
similarity on Morgan fingerprints.  It allows the dashboard to
identify the most structurally similar compounds from the training
set to a user‑submitted amine, providing some context for the
prediction.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors

def _fingerprint(smi: str, n_bits: int = 2048):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)


def top_n_similar(query_smiles: str, candidate_smiles: Iterable[str], n: int = 5) -> List[Tuple[str, float]]:
    """Return the top‑``n`` most similar SMILES and their Tanimoto scores.

    Parameters
    ----------
    query_smiles : str
        The SMILES string to compare against the candidate set.
    candidate_smiles : Iterable[str]
        A collection of SMILES strings representing the reference set.
    n : int, optional (default=5)
        The number of top hits to return.

    Returns
    -------
    list of (smiles, similarity)
        The highest scoring candidates in descending order of similarity.
    """
    qfp = _fingerprint(query_smiles)
    if qfp is None:
        return []
    results: List[Tuple[str, float]] = []
    for smi in candidate_smiles:
        fp = _fingerprint(smi)
        if fp is None:
            continue
        sim = DataStructs.TanimotoSimilarity(qfp, fp)
        results.append((smi, float(sim)))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:n]