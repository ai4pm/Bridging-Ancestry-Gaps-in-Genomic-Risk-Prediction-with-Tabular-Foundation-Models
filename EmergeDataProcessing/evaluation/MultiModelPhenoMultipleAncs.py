"""
Run Random Forest + Elastic-net + TabPFN on local TSV genotype+covariate data,
stratified by RACE groups. Produces one perf_*.pkl per phenotype with
one row per model (random_forest, elasticnet_logreg, tabpfn_off_the_shelf).

Usage example
-------------
python MultiModelPhenoMultipleAncs.py \
  --top-data-dirs \
    /lustre/isaac24/scratch/adas23/dbGapData/Emerge/acei_reusePGEN_20251227-183112 \
    /lustre/isaac24/scratch/adas23/dbGapData/Emerge/crf_reusePGEN_20251227-185413 \
    /lustre/isaac24/scratch/adas23/dbGapData/Emerge/div_reusePGEN_20251228-215153 \
    /lustre/isaac24/scratch/adas23/dbGapData/Emerge/gerd_reusePGEN_20251228-173904 \
    /lustre/isaac24/scratch/adas23/dbGapData/Emerge/hf_reusePGEN_20251228-001128 \
    /lustre/isaac24/scratch/adas23/dbGapData/Emerge/t2d_reusePGEN_20251217-185458 \
  --output-dir /lustre/.../IclLowSampleDensityRegime/ResultsMultipleAncsResults\ ISMB2025 \
  --ci-pct 85 \
  --num-bootstraps 100 \
  --seed 1990 \
  --top-k-snps 50 \
  --use-covars \
  --val-size 0.2
"""

import gc
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier
import torch

COVAR_COLS_FIXED = ["SEX_NUM", "BMI_OBSERVATION_AGE", "BODY_MASS_INDEX"]
RACE_CODE_TO_NAME: Dict[str, str] = {
    "C16352": "Black or African American",
    "C17998": "Unknown",
    "C41219": "Native Hawaiian or other Pacific Islander",
    "C41259": "American Indian or Alaska Native",
    "C41260": "Asian",
    "C41261": "White",
    "C43234": "Not Reported",
    "NA": "Not Assessed",
    ".": "Missing",
}
EXCLUDE_RACE_CODES = {"C17998", "C43234", "NA", "."}

RF_PARAM_CANDIDATES: List[Dict] = [
    dict(max_depth=None, min_samples_leaf=1, max_features="sqrt"),
    dict(max_depth=None, min_samples_leaf=5, max_features="sqrt"),
    dict(max_depth=None, min_samples_leaf=10, max_features="sqrt"),
    dict(max_depth=10, min_samples_leaf=1, max_features="sqrt"),
    dict(max_depth=10, min_samples_leaf=5, max_features="sqrt"),
    dict(max_depth=20, min_samples_leaf=1, max_features="sqrt"),
    dict(max_depth=20, min_samples_leaf=5, max_features="sqrt"),
    dict(max_depth=None, min_samples_leaf=5, max_features=0.2),
    dict(max_depth=20, min_samples_leaf=5, max_features=0.2),
    dict(max_depth=20, min_samples_leaf=5, max_features=0.6),
    dict(max_depth=30, min_samples_leaf=5, max_features=0.6),
]

ELASTICNET_C_VALUES: List[float] = list(np.logspace(-6, 6, 20))

ELASTICNET_L1_VALUES: List[float] = [.15, .5, 0.85]

ELASTICNET_PARAM_GRID: List[Tuple[float, float]] = [
    (c_val, l1_val) for c_val in ELASTICNET_C_VALUES for l1_val in ELASTICNET_L1_VALUES
]

def find_local_inputs(top_data_dir: str, pheno: str) -> Tuple[str, str, str]:
    combined = os.path.join(top_data_dir, "combined")
    train_path = os.path.join(combined, f"{pheno}_tabular_data_train_with_pca.tsv")
    test_path = os.path.join(combined, f"{pheno}_tabular_data_test_with_pca.tsv")
    snp_path = os.path.join(combined, f"{pheno}_snp_info.tsv")
    missing = [p for p in [train_path, test_path, snp_path] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing expected file(s): {missing}")
    return train_path, test_path, snp_path

def get_topk_snp_ids_chrpos(df_snp: pd.DataFrame, k: int) -> set:
    top = df_snp.sort_values("P", ascending=True).head(k)["NEWID"].astype(str)
    return set(top.map(lambda s: ":".join(s.split(":")[:2])))

def dosage_chrpos_from_colname(col: str) -> Optional[str]:
    if ":" not in col:
        return None
    parts = str(col).split(":")
    if len(parts) < 2:
        return None
    return f"{parts[0]}:{parts[1]}"

def get_feature_cols(
    df: pd.DataFrame,
    label_col: str,
    use_covars: bool,
    include_pca: bool,
    allowed_chrpos: Optional[set] = None,
) -> Tuple[List[str], List[str], List[str]]:
    cols = list(df.columns)
    dosage_cols_all = [c for c in cols if ":" in c]
    if allowed_chrpos is not None:
        dosage_cols = [c for c in dosage_cols_all if dosage_chrpos_from_colname(c) in allowed_chrpos]
    else:
        dosage_cols = dosage_cols_all
    covar_cols = [c for c in COVAR_COLS_FIXED if c in cols] if use_covars else []
    pca_cols = [c for c in cols if str(c).startswith("PC")] if include_pca else []
    feature_cols = dosage_cols + covar_cols + pca_cols
    return feature_cols, dosage_cols, covar_cols + pca_cols

def prepare_X_y(df: pd.DataFrame, feature_cols: List[str], label_col: str):
    X = df[feature_cols].copy()
    y = df[label_col].astype(int).to_numpy()
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y

def roc_auc_with_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    num_bootstraps: int,
    ci_pct: float,
    seed: int,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(num_bootstraps):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        s_b = y_score[idx]
        if len(np.unique(y_b)) < 2:
            continue
        aucs.append(float(roc_auc_score(y_b, s_b)))
    if len(aucs) == 0:
        return np.nan, np.nan, np.nan
    alpha = (100.0 - ci_pct) / 2.0
    lo = float(np.percentile(aucs, alpha))
    med = float(np.percentile(aucs, 50.0))
    hi = float(np.percentile(aucs, 100.0 - alpha))
    return med, lo, hi

def pct_positive(y: np.ndarray) -> float:
    if y is None or len(y) == 0:
        return np.nan
    return 100.0 * float(np.mean(np.asarray(y) == 1))

def pheno_from_dirname(top_data_dir: str) -> str:
    base = os.path.basename(top_data_dir.rstrip("/"))
    return base.split("_")[0]

def fit_predict_tabpfn_proba(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
) -> np.ndarray:
    if TabPFNClassifier is None:
        raise ImportError("TabPFNClassifier import failed. Ensure `tabpfn` is installed.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[TabPFN] device={device} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} | "
        f"torch.cuda.device_count()={torch.cuda.device_count()}"
    )
    clf = TabPFNClassifier(device=device, ignore_pretraining_limits=True)
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)
    return proba[:, 1].astype(np.float64)

def _maybe_impute(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    if train_df.isna().any().any() or test_df.isna().any().any():
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="most_frequent")
        X_train = imp.fit_transform(train_df).astype(np.float32)
        X_test = imp.transform(test_df).astype(np.float32)
    else:
        X_train = train_df.to_numpy(dtype=np.float32, copy=False)
        X_test = test_df.to_numpy(dtype=np.float32, copy=False)
    return X_train, X_test

def _split_train_val(
    X_train_all: np.ndarray,
    y_train: np.ndarray,
    val_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    use_val = val_size is not None and 0.0 < val_size < 0.5
    if not use_val or len(y_train) < 10:
        return X_train_all, None, y_train, None, False
    try:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train_all,
            y_train,
            test_size=float(val_size),
            random_state=int(seed),
            stratify=y_train,
        )
    except ValueError as err:
        print(f"[VAL-SPLIT-WARN] falling back to full train split due to: {err}")
        return X_train_all, None, y_train, None, False
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_val)) < 2:
        print("[VAL-SPLIT-WARN] Degenerate stratified split; using full train for all models.")
        return X_train_all, None, y_train, None, False
    print(
        f"[VAL-SPLIT] n_train_all={len(y_train)} -> n_train_sub={len(y_tr)}, n_val={len(y_val)} | val_size={val_size}"
    )
    return X_tr, X_val, y_tr, y_val, True

def _select_rf_params(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> Dict:
    best_auc = -np.inf
    best_params = RF_PARAM_CANDIDATES[0]
    for params in RF_PARAM_CANDIDATES:
        clf = RandomForestClassifier(
            n_estimators=800,
            random_state=int(seed),
            n_jobs=-1,
            class_weight="balanced",
            **params,
        )
        clf.fit(X_tr, y_tr)
        preds = clf.predict_proba(X_val)[:, 1]
        auc = float(roc_auc_score(y_val, preds))
        if auc > best_auc:
            best_auc = auc
            best_params = params
    print(f"[RF-HPO] best_auc={best_auc:.4f} | best_params={best_params}")
    return best_params

def _select_elasticnet_params(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> Tuple[float, float]:
    best_auc = -np.inf
    best_pair = ELASTICNET_PARAM_GRID[0]
    for C_val, l1_ratio in ELASTICNET_PARAM_GRID:
        pipe = Pipeline(
            steps=[
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
                (
                    "lr",
                    LogisticRegression(
                        penalty="elasticnet",
                        solver="saga",
                        max_iter=4000,
                        n_jobs=-1,
                        random_state=int(seed),
                        C=float(C_val),
                        l1_ratio=float(l1_ratio),
                        fit_intercept=True,
                        class_weight=None,
                    ),
                ),
            ]
        )
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict_proba(X_val)[:, 1]
        auc = float(roc_auc_score(y_val, preds))
        if auc > best_auc:
            best_auc = auc
            best_pair = (C_val, l1_ratio)
    print(f"[EN-HPO] best_auc={best_auc:.4f} | best_C={best_pair[0]} | best_l1_ratio={best_pair[1]}")
    return best_pair

def _fit_elasticnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    C_val: float,
    l1_ratio: float,
    seed: int,
) -> np.ndarray:
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            (
                "lr",
                LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    max_iter=4000,
                    n_jobs=-1,
                    random_state=int(seed),
                    C=float(C_val),
                    l1_ratio=float(l1_ratio),
                    fit_intercept=True,
                    class_weight=None,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict_proba(X_test)[:, 1]
    return preds.astype(np.float64)

def evaluate_one_race(
    race_code: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    pheno: str,
    top_data_dir: str,
    outputresults_dir: str,
    ci_pct: float,
    num_bootstraps: int,
    seed: int,
    label_col: str,
    use_covars: bool,
    df_snp: Optional[pd.DataFrame] = None,
    top_k_snps: Optional[int] = None,
    include_pca: bool = False,
    val_size: float = 0.2,
) -> pd.DataFrame:
    tr = df_train[df_train["RACE"].astype(str) == str(race_code)].copy()
    te = df_test[df_test["RACE"].astype(str) == str(race_code)].copy()
    race_name = RACE_CODE_TO_NAME.get(str(race_code), "Other/Unmapped")
    if len(tr) == 0 or len(te) == 0:
        print(f"[SKIP] RACE={race_code}: n_train={len(tr)}, n_test={len(te)}")
        return pd.DataFrame([])
    allowed = None
    if top_k_snps is not None:
        if df_snp is None:
            raise ValueError("df_snp must be provided when top_k_snps is set")
        allowed = get_topk_snp_ids_chrpos(df_snp, top_k_snps)
    feature_cols, _, _ = get_feature_cols(
        tr,
        label_col=label_col,
        use_covars=use_covars,
        include_pca=include_pca,
        allowed_chrpos=allowed,
    )
    missing_train = [c for c in feature_cols + [label_col] if c not in tr.columns]
    missing_test = [c for c in feature_cols + [label_col] if c not in te.columns]
    if missing_train:
        raise ValueError(f"Missing columns in train (RACE={race_code}): {missing_train[:10]}")
    if missing_test:
        raise ValueError(f"Missing columns in test (RACE={race_code}): {missing_test[:10]}")
    X_train_df, y_train = prepare_X_y(tr, feature_cols, label_col)
    X_test_df, y_test = prepare_X_y(te, feature_cols, label_col)
    train_classes = np.unique(y_train)
    test_classes = np.unique(y_test)
    pct_pos_train = pct_positive(y_train)
    pct_pos_test = pct_positive(y_test)
    if len(train_classes) < 2 or len(test_classes) < 2:
        print(
            f"[SKIP-SINGLE-CLASS] RACE={race_code} | n_train={len(y_train)}, n_test={len(y_test)} | "
            f"train_classes={train_classes.tolist()}, test_classes={test_classes.tolist()}"
        )
        return pd.DataFrame([])
    X_train_all, X_test = _maybe_impute(X_train_df, X_test_df)
    X_tr, X_val, y_tr, y_val, has_val = _split_train_val(X_train_all, y_train, val_size, seed)
    rows = []
    tab_scores = fit_predict_tabpfn_proba(X_train_all, y_train, X_test, seed=seed)
    tab_med, tab_lo, tab_hi = roc_auc_with_bootstrap_ci(
        y_test, tab_scores, num_bootstraps=num_bootstraps, ci_pct=ci_pct, seed=seed
    )
    rows.append(dict(
        phenoname=pheno,
        construction_type="local_single",
        ancestry=str(race_code),
        ancestry_name=race_name,
        model="tabpfn_off_the_shelf",
        train_file=os.path.join(top_data_dir, "combined"),
        test_file=os.path.join(top_data_dir, "combined"),
        top_n_variants=(top_k_snps if top_k_snps is not None else -1),
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
        roc_auc=float(tab_med),
        ci_pct=float(ci_pct),
        roc_ci_low=float(tab_lo),
        roc_ci_high=float(tab_hi),
        num_bootstraps=int(num_bootstraps),
        seed=int(seed),
        timestamp=None,
        n_features=int(X_train_all.shape[1]),
        pct_pos_train=float(pct_pos_train),
        pct_pos_test=float(pct_pos_test),
    ))
    if has_val:
        rf_params = _select_rf_params(X_tr, y_tr, X_val, y_val, seed=seed)
        en_params = _select_elasticnet_params(X_tr, y_tr, X_val, y_val, seed=seed)
    else:
        rf_params = RF_PARAM_CANDIDATES[0]
        en_params = (1.0, 0.5)
        print("[HPO-SKIP] Using default RF/ElasticNet params due to missing val split.")
    rf_clf = RandomForestClassifier(
        n_estimators=800,
        random_state=int(seed),
        n_jobs=-1,
        class_weight="balanced",
        **rf_params,
    )
    rf_clf.fit(X_train_all, y_train)
    rf_scores = rf_clf.predict_proba(X_test)[:, 1].astype(np.float64)
    rf_med, rf_lo, rf_hi = roc_auc_with_bootstrap_ci(
        y_test, rf_scores, num_bootstraps=num_bootstraps, ci_pct=ci_pct, seed=seed
    )
    rows.append(dict(
        phenoname=pheno,
        construction_type="local_single",
        ancestry=str(race_code),
        ancestry_name=race_name,
        model="random_forest",
        train_file=os.path.join(top_data_dir, "combined"),
        test_file=os.path.join(top_data_dir, "combined"),
        top_n_variants=(top_k_snps if top_k_snps is not None else -1),
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
        roc_auc=float(rf_med),
        ci_pct=float(ci_pct),
        roc_ci_low=float(rf_lo),
        roc_ci_high=float(rf_hi),
        num_bootstraps=int(num_bootstraps),
        seed=int(seed),
        timestamp=None,
        n_features=int(X_train_all.shape[1]),
        pct_pos_train=float(pct_pos_train),
        pct_pos_test=float(pct_pos_test),
    ))
    en_scores = _fit_elasticnet(
        X_train_all,
        y_train,
        X_test,
        C_val=en_params[0],
        l1_ratio=en_params[1],
        seed=seed,
    )
    en_med, en_lo, en_hi = roc_auc_with_bootstrap_ci(
        y_test, en_scores, num_bootstraps=num_bootstraps, ci_pct=ci_pct, seed=seed
    )
    rows.append(dict(
        phenoname=pheno,
        construction_type="local_single",
        ancestry=str(race_code),
        ancestry_name=race_name,
        model="elasticnet_logreg",
        train_file=os.path.join(top_data_dir, "combined"),
        test_file=os.path.join(top_data_dir, "combined"),
        top_n_variants=(top_k_snps if top_k_snps is not None else -1),
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
        roc_auc=float(en_med),
        ci_pct=float(ci_pct),
        roc_ci_low=float(en_lo),
        roc_ci_high=float(en_hi),
        num_bootstraps=int(num_bootstraps),
        seed=int(seed),
        timestamp=None,
        n_features=int(X_train_all.shape[1]),
        pct_pos_train=float(pct_pos_train),
        pct_pos_test=float(pct_pos_test),
    ))
    del tr, te, X_train_df, X_test_df, X_train_all, X_test, tab_scores, rf_scores, en_scores
    gc.collect()
    return pd.DataFrame(rows)

def run_one_pheno(
    top_data_dir: str,
    outputresults_dir: str,
    ci_pct: float,
    num_bootstraps: int,
    seed: int,
    use_covars: bool,
    race_codes: Optional[List[str]] = None,
    top_k_snps: Optional[int] = None,
    include_pca: bool = False,
    label_col: Optional[str] = None,
    val_size: float = 0.2,
) -> pd.DataFrame:
    pheno = pheno_from_dirname(top_data_dir)
    if label_col is None:
        label_col = f"{pheno}_LABEL"
    train_path, test_path, snp_path = find_local_inputs(top_data_dir, pheno)
    df_train = pd.read_csv(train_path, sep="\t")
    df_test = pd.read_csv(test_path, sep="\t")
    df_snp = pd.read_csv(snp_path, sep="\t")
    if race_codes is None:
        race_codes = sorted(set(df_train["RACE"].astype(str).unique()) | set(df_test["RACE"].astype(str).unique()))
    filtered_race_codes = []
    for rc in race_codes:
        rc_str = str(rc)
        if rc_str in EXCLUDE_RACE_CODES:
            n_tr = int((df_train["RACE"].astype(str) == rc_str).sum())
            n_te = int((df_test["RACE"].astype(str) == rc_str).sum())
            print(f"[SKIP-EXCLUDED-RACE] RACE={rc_str} | n_train={n_tr}, n_test={n_te}")
        else:
            filtered_race_codes.append(rc)
    race_codes = filtered_race_codes
    all_dfs = []
    for rc in race_codes:
        df_rc = evaluate_one_race(
            race_code=str(rc),
            df_train=df_train,
            df_test=df_test,
            pheno=pheno,
            top_data_dir=top_data_dir,
            outputresults_dir=outputresults_dir,
            ci_pct=ci_pct,
            num_bootstraps=num_bootstraps,
            seed=seed,
            label_col=label_col,
            use_covars=use_covars,
            df_snp=df_snp,
            top_k_snps=top_k_snps,
            include_pca=include_pca,
            val_size=val_size,
        )
        if len(df_rc):
            all_dfs.append(df_rc)
    if len(all_dfs) == 0:
        return pd.DataFrame([])
    out_df = pd.concat(all_dfs, ignore_index=True)
    os.makedirs(outputresults_dir, exist_ok=True)
    top_tag = str(top_k_snps) if top_k_snps is not None else "all"
    out_path = os.path.join(outputresults_dir, f"perf_{pheno}_top{top_tag}_C{int(ci_pct)}.pkl")
    out_df.to_pickle(out_path)
    print(f"[WROTE] {out_path}")
    return out_df

def run_many(
    top_data_dirs: List[str],
    outputresults_dir: str,
    ci_pct: float,
    num_bootstraps: int,
    seed: int,
    use_covars: bool,
    race_codes: Optional[List[str]] = None,
    top_k_snps: Optional[int] = None,
    include_pca: bool = False,
    val_size: float = 0.2,
) -> pd.DataFrame:
    all_out = []
    for d in top_data_dirs:
        print(f"\n##### RUN DIR={d} #####")
        df = run_one_pheno(
            top_data_dir=d,
            outputresults_dir=outputresults_dir,
            ci_pct=ci_pct,
            num_bootstraps=num_bootstraps,
            seed=seed,
            use_covars=use_covars,
            race_codes=race_codes,
            top_k_snps=top_k_snps,
            include_pca=include_pca,
            val_size=val_size,
        )
        if len(df):
            all_out.append(df)
    if len(all_out) == 0:
        return pd.DataFrame([])
    return pd.concat(all_out, ignore_index=True)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--top-data-dirs", required=True, nargs="+")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--ci-pct", type=float, default=85.0)
    ap.add_argument("--num-bootstraps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-k-snps", type=int, default=50)
    ap.add_argument("--use-covars", action="store_true")
    ap.add_argument("--include-pca", action="store_true")
    ap.add_argument("--val-size", type=float, default=0.2, help="Fraction of train rows used for validation")
    args = ap.parse_args()

    all_perf_df = run_many(
        top_data_dirs=args.top_data_dirs,
        outputresults_dir=args.output_dir,
        ci_pct=args.ci_pct,
        num_bootstraps=args.num_bootstraps,
        seed=args.seed,
        use_covars=args.use_covars,
        race_codes=None,
        top_k_snps=args.top_k_snps,
        include_pca=args.include_pca,
        val_size=args.val_size,
    )
    if len(all_perf_df):
        print(all_perf_df[["phenoname", "ancestry", "model"]].value_counts())
    else:
        print("No results produced (all strata may have been skipped).")
