"""CASMI26 sim2 v2 (H1 step 1): replay the PUBLIC 0.480 PubChem-only channel (frozen V17 probe_one) on train molecules
treated as 'no public spectrum, answer only in PubChem' -- no forced truth insertion.

Faithful to inner34 V17_PATCH / inner26 / inner43 of kernels/sota0480 (decoded in research/ref-notebooks/sota0480_decoded):
  * stores: PubChem tier + delta_pc + growth_pc, +-10 ppm around the median neutral mass of the molecule's spectra;
  * pass 1 = ECFP4 sub-bit partial f.z, top PC_N1 = 5000, union top POP_UNION = 200 by the full public pop;
  * pop = ls + lp + 0.5*(src_mask & 1) + 1.0*np + 0.5*lotus_log(lotus) + 0.5*syn;
  * pass 2 = full selected-bit f.z, zf over the pass-2 set, S = zf + 0.15*pop, walk S order, score_key dedupe,
    drop keys in the candidate pool (train U COCONUT) -- EXCEPT the molecule's own key (it plays 'not in pool');
  * promotion evidence (S, pop, raw_fz) of every listed key, fz_top (best non-pool raw f.z), best_pool_fz
    (max f.z over the pool window 10 ppm, fallback 30 ppm, own key removed).
Differences we cannot avoid: z comes from the out-of-fold fold-safe FPNet k only (public: 1.5*mean(A, B, fold0) with
A/B trained on all train). raw values are stored UNSCALED; multiply by 1.5 for the public raw scale (rel gates 150/600).
Spectra: NP libraries, 7 test adducts, mass-consistent, up to 16 (public cap), both polarities like molecule_logits.
Outputs (/kaggle/working): sim2v2_mols.parquet (per molecule), sim2v2_rows.parquet (top EXPORT listed keys + truth row
if it was listed deeper), sim2v2_z.npy. CPU only, time-boxed.
"""
import os, subprocess, sys, importlib.metadata
from pathlib import Path
try:
    _v = importlib.metadata.version('rdkit')
except importlib.metadata.PackageNotFoundError:
    _v = ''
if _v.replace('.03.', '.3.') != '2026.3.3':
    _tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    _w = sorted(Path('/kaggle/input').rglob(f'rdkit-2026.3.3-{_tag}-*.whl'))
    assert _w, 'rdkit wheel missing for ' + _tag
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', str(_w[0])])
import base64, glob, json, time, zlib, traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

T0 = time.time()
TIME_BUDGET = float(os.environ.get('SIM2_BUDGET', 10.8 * 3600))
PPM = 10.0
PC_N1 = 5000
POP_UNION = 200
POP_LAM = 0.15
SRC_BONUS, SRC_BITS, NP_BONUS, LOTUS_W, SYN_W = 0.5, 1, 1.0, 0.5, 0.5
EXPORT = 100           # listed keys exported per molecule (public list uses 25)
MAX_SPEC = 16
NWORK = 4
NP_LIBS = {'riken', 'gnps', 'msdial', 'massbank', 'mona', 'spectraverse', 'enveda-np-examples'}
TEST_ADDUCTS = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']
SELECTION = json.loads(zlib.decompress(base64.b64decode('__SELECTION__')))


def find(pattern):
    hits = sorted(glob.glob('/kaggle/input/**/' + pattern, recursive=True), key=len)
    assert hits, pattern
    return hits[0]


CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/code/casmi/chem.py')))
FOLD_DIR = os.path.dirname(find('casmi26-fold-safe-fpnet/fpnet_fold0.pt'))
POP_DIR = os.path.dirname(find('casmi26-pubchem-popularity-prior/pc_lsid.npy'))
TIER_DIR = os.path.dirname(find('casmi26-pubchem-popularity-prior/**/pc_mass.npy'))
POOL_DIR = os.path.dirname(find('casmi26-v2-pool/pool_meta.parquet'))
TRAIN = find('enveda-CASMI26-molecule-id-mass-spectra/train.parquet')
sys.path.insert(0, CODE)
print('code', CODE, '\nfold', FOLD_DIR, '\npop', POP_DIR, '\ntier', TIER_DIR, '\npool', POOL_DIR, '\ntrain', TRAIN, flush=True)
BITS = np.load(os.path.join(FOLD_DIR, 'fp_bits.npy'))
assert np.array_equal(BITS, np.load(os.path.join(POOL_DIR, 'fp_bits.npy'))), 'bit order differs'

# ---------------------------------------------------------------- 1. spectra -> out-of-fold z (public molecule_logits)
import pyarrow.dataset as ds

sel = pd.DataFrame(SELECTION)
cols = ['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
        'ms2_normalized_intensities', 'collision_energy_ev']
sp = ds.dataset(TRAIN).to_table(columns=cols, filter=ds.field('inchikey14').isin(list(set(sel.ik14)))).to_pandas()
sp = sp[sp.ingest_lib.isin(NP_LIBS) & sp.adduct.isin(TEST_ADDUCTS)].reset_index(drop=True)
print('spectra', len(sp), 'molecules', sp.inchikey14.nunique(), f'{time.time()-T0:.0f}s', flush=True)

import torch
from casmi import chem, fpnet
from casmi.spectra import merge_spectra

torch.set_num_threads(4)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def molecule_items(g, mono):
    """Public molecule_logits inputs: every spectrum (cap 16) as a single item + one merged item per polarity."""
    nm = chem.neutral_mass(g.precursor_mz.values, g.adduct.values)
    keep = np.abs(nm - mono) <= mono * 10e-6
    g, nm = g[keep], nm[keep]
    if not len(g):
        return None
    # balanced across polarity like a test molecule: positives first then negatives, capped
    g = pd.concat([g[g.ionization_mode == 'positive'].head(MAX_SPEC // 2 if (g.ionization_mode == 'negative').any() else MAX_SPEC),
                   g[g.ionization_mode == 'negative'].head(MAX_SPEC // 2 if (g.ionization_mode == 'positive').any() else MAX_SPEC)])
    spectra = []
    for r in g.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                            mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                            ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
        ce_ok = s['ce'] is not None and not np.isnan(s['ce'])
        items_s.append(dict(mz=pm, it=pi, prec=float(s['prec']), adduct_ix=chem.adduct_index(s['adduct']),
                            ce=float(s['ce']) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                            n_merged=min(int(s.get('ce_n', 1)), 8), mode=float(s['mode'])))
    items_m = []
    for md in (1, -1):
        grp = [s for s in spectra if s['mode'] == md]
        if not grp:
            continue
        mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
        prec = float(np.median([s['prec'] for s in grp]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s['ce'] for s in grp if s['ce'] is not None and not np.isnan(s['ce'])]
        adducts = [s['adduct'] for s in grp]
        ad = max(adducts, key=adducts.count)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(sum(max(1, int(s.get('ce_n', 1))) for s in grp), 8), mode=float(md)))
    target = float(np.median(chem.neutral_mass(np.array([s['prec'] for s in spectra]), np.array([s['adduct'] for s in spectra]))))
    return items_s, items_m, target, len(spectra), int((g.ionization_mode == 'positive').sum()), int((g.ionization_mode == 'negative').sum())


groups = dict(tuple(sp.groupby('inchikey14')))
mols = []
for r in sel.itertuples():
    g = groups.get(r.ik14)
    if g is None:
        continue
    v = molecule_items(g, r.mass)
    if v is None:
        continue
    items_s, items_m, target, n, npos, nneg = v
    try:
        tkey = chem.score_key(r.smiles)
    except Exception:
        tkey = None
    mols.append(dict(ik14=r.ik14, fold=int(r.fold), mass=float(r.mass), src=r.src, smiles=r.smiles, truth_key=tkey,
                     target=target, n_spec=n, n_pos=npos, n_neg=nneg, items_s=items_s, items_m=items_m))
print('molecules ready', len(mols), f'{time.time()-T0:.0f}s', flush=True)

with torch.no_grad():
    for k in range(5):
        model = fpnet.load_model(os.path.join(FOLD_DIR, f'fpnet_fold{k}.pt'), dev)
        mk = [m for m in mols if m['fold'] == k]
        for m in mk:
            zs = model(*fpnet.collate(m['items_s'], dev))[0].float().cpu().numpy()
            zm = model(*fpnet.collate(m['items_m'], dev))[0].float().cpu().numpy()
            m['z'] = (0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)
        del model
        print('fold', k, 'scored', len(mk), f'{time.time()-T0:.0f}s', flush=True)
for m in mols:
    del m['items_s'], m['items_m']

# ---------------------------------------------------------------- 2. PubChem channel (workers), V17 probe_one
_W = {}


def init():
    sys.path.insert(0, CODE)
    from casmi import chem as c
    _W['chem'] = c
    r = c._rdkit()
    _W['Chem'] = r['Chem']; _W['gen'] = r['gen'].GetMorganGenerator(radius=2, fpSize=4096)
    _W['sel_e'] = np.where(BITS < 4096)[0]; _W['raw_e'] = BITS[_W['sel_e']]
    sys.path.insert(0, POP_DIR)
    from aligned_public_priors import load_lotus_refs, lotus_log_prior
    _W['lotus_log'] = lotus_log_prior
    mass = np.load(os.path.join(TIER_DIR, 'pc_mass.npy'), mmap_mode='r')
    base = dict(name='tier', mass=mass, off=np.load(os.path.join(TIER_DIR, 'pc_off.npy'), mmap_mode='r'),
                buf=np.load(os.path.join(TIER_DIR, 'pc_smiles.npy'), mmap_mode='r'),
                ls=np.load(os.path.join(POP_DIR, 'pc_lsid.npy'), mmap_mode='r'),
                lp=np.load(os.path.join(POP_DIR, 'pc_lpmid.npy'), mmap_mode='r'),
                sm=np.load(os.path.join(POP_DIR, 'pc_src_mask.npy'), mmap_mode='r'),
                np=np.load(os.path.join(POP_DIR, 'pc_np.npy'), mmap_mode='r'),
                lotus=load_lotus_refs(POP_DIR, tier_rows=len(mass)),
                syn=np.load(os.path.join(POP_DIR, 'pc_lsynonyms.npy'), mmap_mode='r'),
                ik=np.load(os.path.join(POP_DIR, 'pc_ik14.npy'), mmap_mode='r'))
    stores = [base]
    for prefix in ('delta_pc', 'growth_pc'):
        if not os.path.isfile(os.path.join(POP_DIR, prefix + '_mass.npy')):
            continue
        st = dict(name=prefix)
        for key, suf in [('mass', 'mass'), ('off', 'off'), ('buf', 'smiles'), ('ls', 'lsid'), ('lp', 'lpmid'), ('sm', 'src_mask'),
                         ('np', 'np'), ('lotus', 'lotus_refs'), ('syn', 'lsynonyms'), ('ik', 'ik14')]:
            st[key] = np.load(os.path.join(POP_DIR, f'{prefix}_{suf}.npy'), mmap_mode='r')
        stores.append(st)
    _W['stores'] = stores
    pm = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key', 'mass'])
    _W['pool_keys'] = set(pm.key.values.tolist())
    _W['pool_key_arr'] = pm.key.values
    _W['pmass'] = pm.mass.values.astype(np.float64)
    _W['pfp'] = np.load(os.path.join(POOL_DIR, 'pool_fp.npy'), mmap_mode='r')


def window_bundle(target):
    tol = target * PPM * 1e-6
    smis, parts, counts = [], {k: [] for k in ('ls', 'lp', 'sm', 'np', 'lotus', 'syn', 'ik')}, {}
    for st in _W['stores']:
        a = int(np.searchsorted(st['mass'], target - tol, 'left')); b = int(np.searchsorted(st['mass'], target + tol, 'right'))
        counts[st['name']] = b - a
        if b <= a:
            continue
        off = np.asarray(st['off'][a:b + 1], np.int64)
        raw = bytes(st['buf'][off[0]:off[-1]]); first = int(off[0])
        smis.extend(raw[int(off[i]) - first:int(off[i + 1]) - first].decode('ascii') for i in range(b - a))
        for k in parts:
            parts[k].append(np.asarray(st[k][a:b]))
    pri = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in parts.items()}
    return smis, pri, counts


def best_pool_fz(target, z, own_key):
    pmass = _W['pmass']
    for ppm in (10e-6, 30e-6):
        tol = target * ppm
        a = int(np.searchsorted(pmass, target - tol, 'left')); b = int(np.searchsorted(pmass, target + tol, 'right'))
        keep = np.where(_W['pool_key_arr'][a:b] != own_key)[0]
        if len(keep):
            F = np.unpackbits(np.asarray(_W['pfp'][a:b])[keep], axis=1)[:, :len(BITS)].astype(np.float64)
            return float((F @ z.astype(np.float64)).max()), ppm * 1e6, len(keep)
    return float('nan'), 0.0, 0


def probe(m):
    t0 = time.time()
    try:
        return _probe(m, t0)
    except Exception:
        return dict(ik14=m['ik14'], error=traceback.format_exc()[-800:], secs=time.time() - t0), None


def _probe(m, t0):
    c = _W['chem']; Chem = _W['Chem']; gen = _W['gen']
    z = m['z']; own = m['truth_key']
    info = dict(ik14=m['ik14'], n_window=0, truth_in_window=False, truth_pass1_rank=-1, truth_in_pass2=False,
                truth_list_rank=-1, truth_S_rank=-1, n_pass2=0, n_in_pool=0, n_listed=0, fz_top=np.nan)
    bp, bp_ppm, bp_n = best_pool_fz(m['target'], z, own)
    info.update(best_pool_fz=bp, best_pool_ppm=bp_ppm, best_pool_n=bp_n)
    smis, pri, counts = window_bundle(m['target'])
    n = len(smis)
    info['n_window'] = n
    info.update({f'n_{k}': v for k, v in counts.items()})
    if n == 0:
        info['secs'] = time.time() - t0
        return info, None
    truth_ik = pri['ik'].astype('U14') == m['ik14']
    info['truth_in_window'] = bool(truth_ik.any())
    E = np.zeros((n, len(_W['raw_e'])), np.float32); ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(mol)[_W['raw_e']]; ok[i] = True
    sc1 = E @ z[_W['sel_e']].astype(np.float32); sc1[~ok] = -np.inf
    del E
    rank1 = np.empty(n, np.int64); rank1[np.argsort(-sc1, kind='stable')] = np.arange(1, n + 1)
    if truth_ik.any():
        info['truth_pass1_rank'] = int(rank1[truth_ik].min())
    n1 = min(PC_N1, int(ok.sum()))
    if n1 == 0:
        info['secs'] = time.time() - t0
        return info, None
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    f32 = lambda k: np.asarray(pri[k], np.float32)
    pop = (f32('ls') + f32('lp') + SRC_BONUS * ((np.asarray(pri['sm']).astype(np.int64) & SRC_BITS) != 0)
           + NP_BONUS * (np.asarray(pri['np']) != 0) + LOTUS_W * np.asarray(_W['lotus_log'](pri['lotus']), np.float32)
           + SYN_W * f32('syn')).astype(np.float32)
    pp = np.where(ok, pop, -np.inf); ku = min(POP_UNION, int(ok.sum()))
    top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    fz, idx = [], []
    for i in top1:
        fp = c.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[BITS].astype(np.float32) @ z)); idx.append(int(i))
    info['n_pass2'] = len(idx)
    if not idx:
        info['secs'] = time.time() - t0
        return info, None
    fz = np.asarray(fz, np.float64); idx = np.asarray(idx)
    info['truth_in_pass2'] = bool(truth_ik[idx].any())
    keyc = {}

    def key(j):
        if j not in keyc:
            try:
                keyc[j] = c.score_key(smis[idx[j]])
            except Exception:
                keyc[j] = None
        return keyc[j]

    pool = _W['pool_keys']
    for j in np.argsort(-fz, kind='stable'):
        k = key(j)
        if k is not None and (k not in pool or k == own):
            info['fz_top'] = float(fz[j]); break
    zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    S = zf + POP_LAM * pop[idx]
    order = np.argsort(-S, kind='stable')
    seen, rows, rank = set(), [], 0
    for j in order:
        k = key(j)
        if k is None or k in seen:
            continue
        seen.add(k)
        if k in pool and k != own:
            info['n_in_pool'] += 1
            continue
        rank += 1
        is_t = (k == own) or bool(truth_ik[idx[j]])
        if is_t and info['truth_S_rank'] < 0:
            info['truth_S_rank'] = rank
            if rank <= 25:
                info['truth_list_rank'] = rank
        if rank <= EXPORT or is_t:
            i = idx[j]
            rows.append(dict(ik14=m['ik14'], rank=rank, key=k, smiles=smis[i], S=float(S[j]), zf=float(zf[j]),
                             pop=float(pop[i]), raw_fz=float(fz[j]), sc1=float(sc1[i]), is_truth=is_t,
                             ls=float(pri['ls'][i]), lp=float(pri['lp'][i]), syn=float(pri['syn'][i]),
                             np_flag=int(pri['np'][i] != 0), src1=int((int(pri['sm'][i]) & 1) != 0),
                             lotus=float(pri['lotus'][i])))
        if rank >= EXPORT and info['truth_S_rank'] > 0:
            break
        if rank >= 400 or len(keyc) >= 1500:      # cap score_key work (tautomer canon is slow)
            break
    info['n_listed'] = min(rank, 25)
    if rows:
        top = [r for r in rows if r['rank'] == 1]
        sec = [r for r in rows if r['rank'] == 2]
        if top:
            info.update(S1=top[0]['S'], pop1=top[0]['pop'], raw1=top[0]['raw_fz'], top1_is_truth=top[0]['is_truth'])
        if sec:
            info.update(S2=sec[0]['S'], raw2=sec[0]['raw_fz'])
    info['fz_mu'], info['fz_sd'] = float(fz.mean()), float(fz.std())
    info['secs'] = time.time() - t0
    return info, pd.DataFrame(rows) if rows else None


if __name__ == '__main__':
    order = np.random.default_rng(0).permutation(len(mols))
    tasks = [mols[i] for i in order]
    infos, parts, done = [], [], 0

    def flush():
        meta = pd.DataFrame([{k: v for k, v in m.items() if k != 'z'} for m in mols])
        meta = meta.merge(pd.DataFrame(infos), on='ik14', how='left') if infos else meta
        meta.to_parquet('/kaggle/working/sim2v2_mols.parquet', index=False)
        if parts:
            pd.concat(parts, ignore_index=True).to_parquet('/kaggle/working/sim2v2_rows.parquet', index=False)

    np.save('/kaggle/working/sim2v2_z.npy', np.stack([m['z'] for m in mols]).astype(np.float16))
    with Pool(NWORK, initializer=init) as pool:
        for info, df in pool.imap_unordered(probe, tasks, chunksize=1):
            infos.append(info)
            if df is not None:
                parts.append(df)
            done += 1
            if 'error' in info and sum('error' in x for x in infos) <= 5:
                print('ERROR', info['ik14'], info['error'], flush=True)
            if done % 50 == 0 or done == len(tasks) or done in (4, 12):
                el = time.time() - T0
                ok = [x for x in infos if 'error' not in x]
                lr = [x for x in ok if x.get('truth_list_rank', -1) > 0]
                print(f'{done}/{len(tasks)} {el:.0f}s errors {len(infos)-len(ok)} truth listed {len(lr)} '
                      f'top1 {sum(x.get("truth_list_rank") == 1 for x in ok)} last {info.get("secs", 0):.1f}s', flush=True)
                flush()
            if time.time() - T0 > TIME_BUDGET:
                print('time budget reached, stopping', flush=True)
                pool.terminate()
                break
    flush()
    print('done', done, f'{time.time()-T0:.0f}s', flush=True)
