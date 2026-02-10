"""Feature generation for amine CO₂ absorption prediction.

This module exposes a single function, :func:`featurize_smiles`, which
converts a SMILES string into a flat dictionary of numeric features
compatible with the pretrained machine‑learning model used by the
dashboard.  Features include a handful of traditional physicochemical
descriptors and a 2D circular (Morgan) fingerprint.

The descriptor choices were guided by availability in RDKit and
generality across a broad range of organic amines.  They are easy
to compute for new structures and sufficiently expressive to
capture important variation in size, polarity and ring structure.

If the SMILES string cannot be parsed, the function raises a
``ValueError``; callers should catch this and surface a friendly
error message in the UI.
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

NUM_FINGERPRINT_BITS = 2048  # length of Morgan fingerprint

def featurize_smiles(smiles: str) -> dict[str, float]:
    """Compute a feature dictionary from a SMILES string.

    Parameters
    ----------
    smiles : str
        A valid SMILES representation of a molecule.  The molecule
        should represent a tertiary amine for the downstream model to
        make sense, but this function does not enforce that check.

    Returns
    -------
    dict[str, float]
        A flat mapping of feature names to values.  The keys will
        include simple scalar descriptors (e.g. ``MolWt``, ``LogP``,
        ``TPSA``) and bit indices for the Morgan fingerprint
        (``fp_0`` .. ``fp_2047``).  All values are numeric.

    Raises
    ------
        ValueError
        If the SMILES string cannot be parsed by RDKit.
    """
    # Convert SMILES to RDKit molecule
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    feats: dict[str, float] = {}

    # Scalar descriptors
    feats["MolWt"] = float(Descriptors.MolWt(mol))
    feats["LogP"] = float(Descriptors.MolLogP(mol))
    feats["TPSA"] = float(rdMolDescriptors.CalcTPSA(mol))
    feats["HBD"] = float(rdMolDescriptors.CalcNumHBD(mol))
    feats["HBA"] = float(rdMolDescriptors.CalcNumHBA(mol))
    feats["NumRotatableBonds"] = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    feats["RingCount"] = float(rdMolDescriptors.CalcNumRings(mol))
    feats["FractionCSP3"] = float(rdMolDescriptors.CalcFractionCSP3(mol))
    feats["HeavyAtomCount"] = float(rdMolDescriptors.CalcNumHeavyAtoms(mol))
    feats["NumAromaticRings"] = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    feats["NumAliphaticRings"] = float(rdMolDescriptors.CalcNumAliphaticRings(mol))

    # Circular fingerprint (Morgan radius=2)
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=NUM_FINGERPRINT_BITS)
    for i in range(NUM_FINGERPRINT_BITS):
        feats[f"fp_{i}"] = float(fp.GetBit(i))

    return feats