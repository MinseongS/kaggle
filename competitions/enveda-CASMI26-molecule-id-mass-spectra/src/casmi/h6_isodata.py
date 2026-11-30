"""H6 M1: timsTOF same-formula isomer training set for a self-trained isomer discriminator.

Selects timsTOF spectra (enveda-180 + enveda-np-examples), keeps structures whose molecular formula has >=2 train
structures (in-train isomer decoys), and removes every formula that appears among sim2v2 truths (the M3 evaluation
set) so the M3 channel replay is leak-free at the formula level. Remaining formulas are split 90/10 by formula
(whole isomer sets held out) for the M2 isomer top-1 evaluation.

Outputs (outputs/h6/):
  structs.parquet  inchikey14, smiles, formula, split, n_iso
  spectra.parquet  inchikey14, lib, adduct, precursor_mz, ce, mzs, ints, split
  stats.json

usage: uv run python -m casmi.h6_isodata
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
OUT = Path('outputs/h6')


def formula_of(s: str):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'instrument_type', 'adduct',
            'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
    df = pd.read_parquet('data/comp/train.parquet', columns=cols)
    s = df.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']]
    n_iso = s.groupby('molecular_formula').size()
    tims = df[df.instrument_type.astype(str).str.lower().str.contains('timstof')].copy()
    del df

    sim = pd.read_parquet('data/ext/sim2v2/sim2v2_mols.parquet', columns=['ik14', 'smiles'])
    ban = {f for f in sim.smiles.map(formula_of) if f}
    banned_ik = set(sim.ik14)

    st = s[s.molecular_formula.map(n_iso) >= 2].copy()
    st['n_iso'] = st.molecular_formula.map(n_iso)
    n_before = st.molecular_formula.nunique()
    st = st[~st.molecular_formula.isin(ban) & ~st.inchikey14.isin(banned_ik)]
    forms = np.array(sorted(st.molecular_formula.unique()))
    rng = np.random.default_rng(0)
    val_f = set(rng.choice(forms, size=len(forms) // 10, replace=False))
    st['split'] = np.where(st.molecular_formula.isin(val_f), 'val', 'train')
    st = st.rename(columns={'normalized_smiles': 'smiles', 'molecular_formula': 'formula'})

    sp = tims[tims.inchikey14.isin(set(st.inchikey14))]
    sp = sp.merge(st[['inchikey14', 'split']], on='inchikey14')
    sp = sp.rename(columns={'ingest_lib': 'lib', 'collision_energy_ev': 'ce', 'ms2_mzs': 'mzs',
                            'ms2_normalized_intensities': 'ints'})
    sp = sp[['inchikey14', 'lib', 'adduct', 'precursor_mz', 'ce', 'mzs', 'ints', 'split']]
    # decoys may be any train structure of the same formula (not only timsTOF-measured ones)
    st.to_parquet(OUT / 'structs.parquet', index=False)
    sp.to_parquet(OUT / 'spectra.parquet', index=False)

    tims_ik = set(sp.inchikey14)
    stats = {
        'formulas_with_iso_before_ban': int(n_before), 'banned_sim2v2_formulas': len(ban),
        'formulas': int(st.formula.nunique()), 'val_formulas': len(val_f),
        'structs': int(len(st)), 'structs_with_tims_spectra': len(tims_ik),
        'spectra': {k: int(v) for k, v in sp.split.value_counts().items()},
        'spectra_by_lib': {k: int(v) for k, v in sp.lib.value_counts().items()},
        'median_iso_per_tims_struct': float(st[st.inchikey14.isin(tims_ik)].n_iso.median()),
    }
    (OUT / 'stats.json').write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
