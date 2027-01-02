"""
Note Text Length Homogeneity (B-2)
Usage:
    python LYDUS_Multi_Unstructured_2.py --config config_multi_unstructured_2.yml
"""

import argparse
import os
import yaml
import pandas as pd
import warnings
from itertools import combinations
from scipy.stats import wasserstein_distance, ks_2samp

warnings.filterwarnings('ignore')


# ──────────────────────────────────────────
# 1. Load config
# ──────────────────────────────────────────
def load_config(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    print(f'[CONFIG] Loaded {path}')
    for k, v in cfg.items():
        print(f'       {k:<12}: {v}')
    return cfg


# ──────────────────────────────────────────
# 2. QUIQ -> note DataFrame
# ──────────────────────────────────────────
def get_site_names(q1: pd.DataFrame, q2: pd.DataFrame, cfg: dict = None) -> tuple:
    """Site label: q1 is site 'A', q2 is site 'B' (same convention as Multi_Structured)."""
    return 'A', 'B'


def make_note_df(q1: pd.DataFrame, q2: pd.DataFrame, cfg: dict = None) -> pd.DataFrame:
    q1, q2 = q1.copy(), q2.copy()

    q1['site'], q2['site'] = get_site_names(q1, q2, cfg)
    print(f'[SITE] q1 = {q1["site"].iloc[0] if len(q1) else "-"}  /  q2 = {q2["site"].iloc[0] if len(q2) else "-"}')

    df = pd.concat([q1, q2], ignore_index=True)
    df = df[
        df['Mapping_info_1'].isin(['note_clinical', 'note_rad']) &
        df['Value'].notna()
    ].copy()

    df['Text']        = df['Value'].astype(str)
    df['Token_count'] = df['Text'].str.len()
    df['Note_type']   = (
        df['Mapping_info_1'].astype(str) + '_' + df['Mapping_info_2'].fillna('').astype(str)
    ).str.rstrip('_')

    return df


# ──────────────────────────────────────────
# 3. B-2: note text length homogeneity
# ──────────────────────────────────────────
def run_b2(note_df: pd.DataFrame, min_n_wd: int) -> pd.DataFrame:
    print('=' * 60)
    print('B-2: Note Text Length Homogeneity (%, from the KS statistic)')
    print('=' * 60)

    b2_rows = []

    for note_type, grp in note_df.groupby('Note_type'):
        sites = grp['site'].unique()
        if len(sites) < 2:
            continue

        print(f'\n{"-" * 55}')
        print(f'Note type: {note_type}')
        print(f'{"-" * 55}')

        for s1, s2 in combinations(sites, 2):
            la = grp[grp['site'] == s1]['Token_count'].values
            lb = grp[grp['site'] == s2]['Token_count'].values

            if len(la) < min_n_wd or len(lb) < min_n_wd:
                print(f'\n  [SKIP] {s1} vs {s2}: not enough notes ({len(la)} / {len(lb)}, at least {min_n_wd} needed)')
                continue

            print(f'\n  Compare: {s1} vs {s2}')
            print('  Step 1  Length distribution (characters)')
            print(f'          {s1:<15}  n={len(la):>4}  min={int(la.min()):>6}  mean={int(la.mean()):>6}  max={int(la.max()):>6}')
            print(f'          {s2:<15}  n={len(lb):>4}  min={int(lb.min()):>6}  mean={int(lb.mean()):>6}  max={int(lb.max()):>6}')

            wd = wasserstein_distance(la, lb)
            # KS statistic: largest gap between the two cumulative length distributions, 0 (same) to 1 (no overlap)
            ks = ks_2samp(la, lb, method='asymp').statistic
            homogeneity = round((1 - ks) * 100, 2)

            print(f'  Step 2  Wasserstein distance = {wd:.1f} characters (reference)')
            print(f'          Note lengths differ by {wd:.0f} characters on average between the two sites')
            print(f'  Step 3  KS statistic = {ks:.4f}')
            print(f'          Length homogeneity = {homogeneity:.2f}%  (100% = same length distribution, 0% = no overlap)')

            b2_rows.append({
                'Note_type':            note_type,
                'Site_A':               s1,
                'Site_B':               s2,
                'N_A':                  len(la),
                'N_B':                  len(lb),
                'Mean_A':               round(float(la.mean()), 2),
                'Mean_B':               round(float(lb.mean()), 2),
                'Wasserstein_distance': round(wd, 2),
                'KS_statistic':         round(ks, 4),
                'Length_homogeneity':   homogeneity,
            })

    return pd.DataFrame(b2_rows)


# ──────────────────────────────────────────
# 4. Main
# ──────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='Path to the config file (yml)')
    args = parser.parse_args()

    cfg = load_config(args.config)

    # keep_default_na=False: only empty cells are missing; text values such as 'None'/'NA' stay values (issue #18)
    print(f'\n[LOAD] {cfg["quiq_a_path"]}')
    quiq_1 = pd.read_csv(cfg['quiq_a_path'], low_memory=False, keep_default_na=False, na_values=[''])
    print(f'[LOAD] {cfg["quiq_b_path"]}')
    quiq_2 = pd.read_csv(cfg['quiq_b_path'], low_memory=False, keep_default_na=False, na_values=[''])

    note_df = make_note_df(quiq_1, quiq_2, cfg)
    print(f'\nNumber of notes: {len(note_df):,}')

    if note_df.empty:
        print('FAIL - No note_clinical or note_rad values.')
        print('       Mapping_info_1 values in quiq_a:', quiq_1['Mapping_info_1'].unique()[:10])
        return

    b2 = run_b2(note_df, min_n_wd=cfg['min_n_wd'])

    print('\n' + '=' * 60)
    print('B-2 Final result')
    print('=' * 60)

    os.makedirs(cfg['save_path'], exist_ok=True)
    total_file = os.path.join(cfg['save_path'], 'Note_text_length_homogeneity_total.txt')

    if b2.empty:
        print('[NO RESULT] No note type has enough notes at both sites.')
        with open(total_file, 'w', encoding='utf-8') as f:
            f.write('<LYDUS - Multi Unstructured - Note Text Length Homogeneity>\n')
            f.write('Note Text Length Homogeneity = not computed (no note type with enough notes at both sites)\n')
    else:
        print(b2[['Note_type', 'Site_A', 'Site_B', 'Mean_A', 'Mean_B',
                   'Wasserstein_distance', 'KS_statistic', 'Length_homogeneity']].to_string(index=False))
        out_file = os.path.join(cfg['save_path'], 'Note_text_length_homogeneity.csv')
        b2.to_csv(out_file, index=False, encoding='utf-8-sig')
        print(f'\nResult saved: {out_file}')

        # summary over note types, like the other metrics' *_total files
        wd = pd.to_numeric(b2['Wasserstein_distance'], errors='coerce')
        hom = b2['Length_homogeneity']
        with open(total_file, 'w', encoding='utf-8') as f:
            f.write('<LYDUS - Multi Unstructured - Note Text Length Homogeneity>\n')
            f.write(f'Note types compared = {len(b2)}\n')
            f.write(f'Note Text Length Homogeneity (%) - mean = {hom.mean():.2f}\n')
            f.write(f'Note Text Length Homogeneity (%) - std = {hom.std():.2f}\n')
            f.write(f'Wasserstein distance (characters) - mean = {wd.mean():.2f}\n')
        print(f'Summary saved: {total_file}')


if __name__ == '__main__':
    main()
