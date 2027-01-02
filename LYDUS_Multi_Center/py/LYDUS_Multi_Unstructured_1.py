"""
Note Style Homogeneity (B-1)
Usage:
    python LYDUS_Multi_Unstructured_1.py --config config_multi_unstructured_1.yml
"""

import argparse
import os
import yaml
import pandas as pd
import numpy as np
import warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')


# ──────────────────────────────────────────
# 1. Load config
# ──────────────────────────────────────────
def load_config(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    print(f'[CONFIG] Loaded {path}')
    print(f'       quiq_a_path : {cfg["quiq_a_path"]}')
    print(f'       quiq_b_path : {cfg["quiq_b_path"]}')
    print(f'       save_path   : {cfg["save_path"]}')
    print(f'       sample  : {cfg["sample"]}')
    print(f'       min_n   : {cfg["min_n"]}')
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
# 3. B-1: note style homogeneity
# ──────────────────────────────────────────
def run_b1(note_df: pd.DataFrame, max_sample: int, min_n: int) -> pd.DataFrame:
    print('=' * 60)
    print('B-1: Note Style Homogeneity (%, from TF-IDF + 5-fold CV accuracy)')
    print('=' * 60)

    print('\n[Input summary]')
    summary = note_df.groupby(['site', 'Note_type']).agg(
        Notes=('Text', 'count'),
        Mean_length=('Token_count', 'mean')
    ).round(0)
    print(summary.to_string())

    b1_rows = []

    for note_type, grp in note_df.groupby('Note_type'):
        valid_sites = [
            s for s in grp['site'].unique()
            if len(grp[grp['site'] == s]) >= min_n
        ]
        if len(valid_sites) < 2:
            print(f'\n[SKIP] {note_type}: {len(valid_sites)} site(s) with at least {min_n} notes (2 needed)')
            continue

        print(f'\n{"-" * 55}')
        print(f'Note type: {note_type}')
        print(f'{"-" * 55}')

        # same number of notes from every site (the smallest site's count, capped at `sample`), so the
        # chance accuracy is 1 / number of sites (0.5 for two). With unequal counts a classifier that
        # always predicts the larger site already scores high and the accuracy says nothing about style.
        n_per_site = min(max_sample, min(len(grp[grp['site'] == s]) for s in valid_sites))
        sampled = pd.concat([
            grp[grp['site'] == s].sample(n=n_per_site, random_state=42)
            for s in valid_sites
        ], ignore_index=True)

        for s in valid_sites:
            n = len(sampled[sampled['site'] == s])
            print(f'  Step 1  Sampling  {s}: {n} notes')

        X     = sampled['Text'].tolist()
        y     = sampled['site'].tolist()
        le    = LabelEncoder()
        y_enc = le.fit_transform(y)

        tfidf = TfidfVectorizer(
            max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )
        try:
            X_vec = tfidf.fit_transform(X)
        except ValueError as e:  # e.g. too few notes: no term appears in 2+ documents
            print(f'  [SKIP] TF-IDF vectorization failed: {e}')
            continue
        print(f'  Step 2  TF-IDF vectorization: {X_vec.shape[0]} notes x {X_vec.shape[1]} n-grams')
        print(f'          Labels: {list(zip(le.classes_, range(len(le.classes_))))}')

        k      = min(5, pd.Series(y).value_counts().min())
        if k < 2:  # StratifiedKFold needs at least 2 notes per site
            print('  [SKIP] Fewer than 2 notes per site: cross-validation not possible')
            continue
        cv     = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
        clf    = LogisticRegression(max_iter=1000, C=1.0)
        scores = cross_val_score(clf, X_vec, y_enc, cv=cv, scoring='accuracy')

        print(f'  Step 3  {k}-fold cross-validation')
        for fold_i, s in enumerate(scores):
            bar = '█' * int(s * 20)
            print(f'          Fold {fold_i + 1}  |{bar:<20}|  {s:.3f}')

        clf.fit(X_vec, y_enc)

        mean_acc = float(np.mean(scores))
        std_acc  = float(np.std(scores))
        # style homogeneity (%): accuracy 0.5 (chance, sites cannot be told apart) = 100, accuracy 1.0 = 0.
        # An accuracy below chance also means "cannot be told apart", so it is capped at 100.
        homogeneity = round(float(np.clip((2 - 2 * mean_acc) * 100, 0, 100)), 2)

        print(f'  {"-" * 45}')
        print(f'  CV accuracy (mean) : {mean_acc:.4f}')
        print(f'  CV accuracy (std)  : {std_acc:.4f}')
        print(f'  Style homogeneity  : {homogeneity:.2f}%  (100% = sites cannot be told apart, 0% = fully told apart)')

        b1_rows.append({
            'Note_type':         note_type,
            'Sites':             ' / '.join(sorted(valid_sites)),
            'N_per_site':        n_per_site,
            'Chance_accuracy':   round(1 / len(valid_sites), 4),
            'CV_accuracy_mean':  round(mean_acc, 4),
            'CV_accuracy_std':   round(std_acc, 4),
            'Style_homogeneity': homogeneity,
            'Site_leakage_risk': mean_acc >= 0.85,
        })

    return pd.DataFrame(b1_rows)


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

    b1 = run_b1(note_df, max_sample=cfg['sample'], min_n=cfg['min_n'])

    print('\n' + '=' * 60)
    print('B-1 Final result')
    print('=' * 60)

    os.makedirs(cfg['save_path'], exist_ok=True)
    total_file = os.path.join(cfg['save_path'], 'Note_style_homogeneity_total.txt')

    if b1.empty:
        print('[NO RESULT] No note type has enough notes at both sites.')
        with open(total_file, 'w', encoding='utf-8') as f:
            f.write('<LYDUS - Multi Unstructured - Note Style Homogeneity>\n')
            f.write('Note Style Homogeneity = not computed (no note type with enough notes at both sites)\n')
    else:
        print(b1[['Note_type', 'CV_accuracy_mean', 'CV_accuracy_std', 'Style_homogeneity']].to_string(index=False))
        out_file = os.path.join(cfg['save_path'], 'Note_style_homogeneity.csv')
        b1.to_csv(out_file, index=False, encoding='utf-8-sig')
        print(f'\nResult saved: {out_file}')

        # summary over note types, like the other metrics' *_total files
        acc = b1['CV_accuracy_mean']
        hom = b1['Style_homogeneity']
        with open(total_file, 'w', encoding='utf-8') as f:
            f.write('<LYDUS - Multi Unstructured - Note Style Homogeneity>\n')
            f.write(f'Note types compared = {len(b1)}\n')
            f.write(f'Note Style Homogeneity (%) - mean = {hom.mean():.2f}\n')
            f.write(f'Note Style Homogeneity (%) - std = {hom.std():.2f}\n')
            f.write(f'CV accuracy - mean = {acc.mean():.4f}\n')
            f.write(f'CV accuracy - std = {acc.std():.4f}\n' if len(b1) > 1 else 'CV accuracy - std = nan\n')
            if 'Chance_accuracy' in b1:
                f.write(f'Chance accuracy (equal-size sites) = {b1["Chance_accuracy"].iloc[0]}\n')
            f.write(f'Note types with site leakage risk = {int(b1["Site_leakage_risk"].sum())} / {len(b1)}\n')
        print(f'Summary saved: {total_file}')


if __name__ == '__main__':
    main()
