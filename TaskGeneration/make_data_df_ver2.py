from pathlib import Path
import json
import pickle
from typing import Tuple, List, Sequence, Optional, Dict, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


from make_data_ver2 import simulate_binary_gp_with_clusters_all_nonstationary_raw,  simulate_binary_gp_with_clusters_all_nonstationary   

"""
Clustered GP synthetic data pipeline (dosage 0/1/2).

Core simulator: simulate_binary_gp_with_clusters_all_nonstationary_raw

What makes a dataset "hard" (more non-stationary)?
--------------------------------------------------
- ls_multipliers (per-SNP lengthscales are ℓ_j = multiplier * L_scale1):
    Smaller multipliers -> smaller ℓ_j -> less correlation across ancestry -> HARDER
    The pipeline logs: stationarity_difficulty = mean(ℓ_j) / L_scale1 = mean(multipliers).
    Lower values -> harder datasets.
- cluster_sd_mult (cluster width as fraction of L_scale1):
    Larger cluster_sd_mult -> more within-cluster spread -> more overlap and heterogeneity
    (effect on difficulty depends on model; generally increases sample variability).
- num_clusters:
    More clusters -> more multi-modality in ancestry; can be harder for models that
    don't capture ancestry structure.

Fixed choices:
- Amplitude is fixed to 1.0 (scales effect size variance but not stationarity).
"""


# ============================================================
# Utilities
# ============================================================

def sim_to_Xy(sim_out: dict):
    """Convert simulator output to (X, y, meta). X = [A | G] with dosage in {0,1,2}."""
    A = np.asarray(sim_out["A"])
    G = np.asarray(sim_out["G"])
    y = np.asarray(sim_out["y"]).astype(int)
    X = np.concatenate([A, G], axis=1)
    meta = {
        "A_dim": int(A.shape[1]),
        "N_snps": int(G.shape[1]),
        "M": int(A.shape[0]),
        "varying_mask": np.asarray(sim_out["varying_mask"]),
        "kernel_info": sim_out.get("kernel_info", {}),
        "drift_b": np.asarray(sim_out.get("drift_b", [])),
    }
    return X, y, meta


def fmt_num(x: float) -> str:
    return f"{float(x):g}"


def compute_combo_hash(ls_multipliers: Sequence[float], cluster_sd_mult: float, N: int) -> str:
    """Hash = str(sum(ls_multipliers)) + str(cluster_sd_mult) + str(N)."""
    s = float(np.sum(ls_multipliers))
    return f"{fmt_num(s)}{fmt_num(cluster_sd_mult)}{int(N)}"


def verify_disjoint(train_hashes: Sequence[str], test_hashes: Sequence[str]) -> bool:
    return set(train_hashes).isdisjoint(set(test_hashes))


# ============================================================
# Core IO: one dataset writer (uses BALANCED wrapper)
# ============================================================

def make_sim_payload_and_save(
    *,
    sim_cfg: dict,
    save_path: str,
    valid_set_ratio: float,
    trainval_fraction: float,
    random_seed: int,
) -> Tuple[str, str, dict]:
    """
    Generate one dataset using the **balanced** simulator,
    then save payload + latents (+ stationarity_difficulty) and return manifest row.
    """
    # ---- simulate (BALANCED)
    sim_out = simulate_binary_gp_with_clusters_all_nonstationary(**sim_cfg)

    X_all, y_all, meta = sim_to_Xy(sim_out)
    M = X_all.shape[0]

    rng = np.random.default_rng(random_seed)

    # ---- choose indices for train+val pool
    n_trainval = int(np.floor(M * float(trainval_fraction)))
    idx_all = np.arange(M)
    trainval_idx = rng.choice(idx_all, size=n_trainval, replace=False)
    mask = np.zeros(M, dtype=bool)
    mask[trainval_idx] = True

    X_pool, y_pool = X_all[mask], y_all[mask]
    X_test, y_test = X_all[~mask], y_all[~mask]

    # ---- train/val split within pool
    strat = y_pool if np.unique(y_pool).size >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=float(valid_set_ratio), random_state=random_seed, stratify=strat
    )

    # ---- payload dict
    payload = {
        "train": [X_train, y_train],
        "gradient_signal": [X_val, y_val],
        "HPO": [None, None],
        "holdout": [X_test, y_test],
    }

    # ---- write payload
    payload_path = Path(save_path)
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    with open(payload_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ---- latents (include stationarity_difficulty)
    stationarity_difficulty = float(
        sim_out.get("kernel_info", {}).get("stationarity_difficulty", np.nan)
    )
    latents = {
        "beta": np.asarray(sim_out["beta"]),
        "K_aa": np.asarray(sim_out["K_aa"]),
        "drift_b": np.asarray(sim_out["drift_b"]),
        "varying_mask": np.asarray(sim_out["varying_mask"]),
        "kernel_info": sim_out.get("kernel_info", {}),
        "intercept": float(sim_cfg.get("intercept", 0.0)),
        "logit_noise_sd": float(sim_cfg.get("logit_noise_sd", 0.0)),
        "seed": sim_cfg.get("seed", None),
        "ancestral-codes": np.asarray(sim_out["A"]),
        "stationarity_difficulty": stationarity_difficulty,  # <--- NEW
    }
    latents_path = Path(str(payload_path.with_suffix("")) + "-latents.pkl")
    with open(latents_path, "wb") as f:
        pickle.dump(latents, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ---- manifest row
    A_val = float(sim_cfg.get("amplitude", 1.0))                  # fixed 1.0
    L_scale1 = float(sim_cfg.get("L_scale1", 1.0))
    N_val = int(sim_cfg.get("N"))
    A_dim_val = int(sim_cfg.get("A"))
    kernel_name = sim_cfg.get("kernel", "rbf")
    combo_hash = sim_cfg.get("combo_hash", "")
    num_clusters = int(sim_cfg.get("num_clusters"))

    meta_row = {
        "path_to_dataset": str(payload_path),
        "path_to_latents": str(latents_path),
        "A": A_val,
        "l": L_scale1,
        "A_dim": A_dim_val,
        "N_snps": N_val,
        "M": int(sim_cfg.get("M")),
        "kernel": kernel_name,
        "N_ctrl": N_val,                         # all SNPs vary
        "drift_present": bool(np.any(np.asarray(sim_out["drift_b"]) != 0)),
        # extras (non-breaking)
        "p_ns": 1.0,
        "combo_hash": combo_hash,
        "stationarity_difficulty": stationarity_difficulty,
        "num_clusters": num_clusters,
    }

    return str(payload_path), str(latents_path), meta_row


# ============================================================
#  TRAIN / TEST generator
# ============================================================

def generate_clustered_gp_payloads_train_test(
    *,
    L_scale1_range: Tuple[float, float],
    num_training: int,
    num_testing: int,
    data_dir: str,
    sim_cfg_base: dict,
    train_manifest_csv: str,
    test_manifest_csv: str,
    valid_set_ratio_list: Sequence[float] = (0.2,),
    trainval_fraction_list: Sequence[float] = (0.9,),
    M_list: Sequence[int] = (1500,),
    A_fixed: int = 16,
    ls_multiplier_candidates: Sequence[float] = (500.0, 100.0, 0.5, 0.2, 1.0, 2.0, 0.008),
    cluster_sd_mult_candidates: Sequence[float] = (0.004, 0.002, 0.006, 0.01),
    N_candidates: Sequence[int] = (20, 30, 40, 45),
    num_clusters_candidates: Sequence[int] = (2, 3, 4, 5, 6),
    base_seed: int = 1990,
    rounding: int = 6,
    allow_pair_reuse: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create TRAIN and TEST families (disjoint by combo_hash):
      - amplitude fixed to 1.0
      - L_scale1 ~ Uniform(L_scale1_range)
      - pick 3 distinct ls_multipliers from ls_multiplier_candidates
      - pick cluster_sd_mult from cluster_sd_mult_candidates
      - pick N from N_candidates
      - pick num_clusters from num_clusters_candidates
      - A fixed to A_fixed (default 16)
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(base_seed)

    def _sample_M() -> int:
        return int(rng.choice(M_list))

    def _split_pairs(k: int) -> List[Tuple[float, float]]:
        pairs_pool = [(float(tvf), float(vsr)) for tvf in trainval_fraction_list for vsr in valid_set_ratio_list]
        rng.shuffle(pairs_pool)
        if len(pairs_pool) >= k:
            return pairs_pool[:k]
        if not allow_pair_reuse:
            raise ValueError(
                f"Need {k} unique (trainval_fraction, valid_set_ratio) pairs, "
                f"but only {len(pairs_pool)} available."
            )
        reps = (k + len(pairs_pool) - 1) // len(pairs_pool)
        out = (pairs_pool * reps)[:k]
        print(f"[warn] only {len(pairs_pool)} unique split pairs; reusing to reach {k}.")
        return out

    def _sample_param_combo():
        Ls1 = float(rng.uniform(L_scale1_range[0], L_scale1_range[1]))
        mults = list(ls_multiplier_candidates)
        rng.shuffle(mults)
        ls_mults = tuple(sorted(mults[:3]))              # deterministic hash
        cluster_sd_mult = float(rng.choice(cluster_sd_mult_candidates))
        N = int(rng.choice(N_candidates))
        Kc = int(rng.choice(num_clusters_candidates))
        amp = 1.0                                        # fixed amplitude
        h = compute_combo_hash(ls_mults, cluster_sd_mult, N)
        return amp, ls_mults, cluster_sd_mult, N, Kc, Ls1, h

    def _fname(role: str, amp_val: float, Ls1_val: float, seed: int, M_val: int,
               A_dim_val: int, N_val: int, kernel: str, combo_hash: str, num_clusters: int):
        base = (
            f"gp_M{M_val}_Adim{A_dim_val}_N{N_val}_Nctrl{N_val}_"
            f"{kernel}_{role}_A{amp_val:g}_l{Ls1_val:g}_Kc{num_clusters}_hash{combo_hash}_seed{seed}"
        )
        return out_dir / (base + ".pkl")

    # TRAIN
    train_split_pairs = _split_pairs(int(num_training))
    train_rows = []
    seen_hashes: set[str] = set()

    for i in range(int(num_training)):
        role = "train"
        seed_i = int(base_seed + i)

        amp_i, ls_mults_i, cluster_sd_mult_i, N_i, Kc_i, Ls1_i, hash_i = _sample_param_combo()
        while hash_i in seen_hashes:
            amp_i, ls_mults_i, cluster_sd_mult_i, N_i, Kc_i, Ls1_i, hash_i = _sample_param_combo()
        seen_hashes.add(hash_i)

        M_i = _sample_M()
        tvf_i, vsr_i = train_split_pairs[i]

        sim_cfg = dict(sim_cfg_base)
        sim_cfg.update(dict(
            M=M_i,
            A=A_fixed,
            N=N_i,
            amplitude=amp_i,             # fixed 1.0
            L_scale1=Ls1_i,
            kernel=sim_cfg.get("kernel", "rbf"),
            ls_multipliers=ls_mults_i,
            cluster_sd_mult=cluster_sd_mult_i,
            num_clusters=Kc_i,
            seed=seed_i,
            combo_hash=hash_i,
            # balancing knobs (you can tune globally here)
            range_accepted=sim_cfg_base.get("range_accepted", (0.45, 0.55)),
            oversample_factor=sim_cfg_base.get("oversample_factor", 2),
            max_retries=sim_cfg_base.get("max_retries", 25),
        ))

        save_path = _fname(role, amp_i, Ls1_i, seed_i, M_i, A_fixed, N_i, sim_cfg.get("kernel", "rbf"), hash_i, Kc_i)
        payload_path, latents_path, meta_row = make_sim_payload_and_save(
            sim_cfg=sim_cfg,
            save_path=str(save_path),
            valid_set_ratio=vsr_i,
            trainval_fraction=tvf_i,
            random_seed=seed_i,
        )
        meta_row.update({
            "role": role,
            "seed": seed_i,
            "trainval_fraction": float(tvf_i),
            "valid_set_ratio": float(vsr_i),
            "config_json": json.dumps(sim_cfg, default=float),
        })
        train_rows.append(meta_row)
        print(f"Generated {role} dataset {i+1}/{num_training}: {payload_path}")

    df_train = pd.DataFrame(train_rows)
    Path(train_manifest_csv).parent.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(train_manifest_csv, index=False)

    # TEST (hash-disjoint)
    test_split_pairs = _split_pairs(int(num_testing))
    test_rows = []
    for j in range(int(num_testing)):
        role = "test"
        seed_j = int(base_seed + int(num_training) + j)

        amp_j, ls_mults_j, cluster_sd_mult_j, N_j, Kc_j, Ls1_j, hash_j = _sample_param_combo()
        while hash_j in seen_hashes:
            amp_j, ls_mults_j, cluster_sd_mult_j, N_j, Kc_j, Ls1_j, hash_j = _sample_param_combo()
        seen_hashes.add(hash_j)

        M_j = _sample_M()
        tvf_j, vsr_j = test_split_pairs[j]

        sim_cfg = dict(sim_cfg_base)
        sim_cfg.update(dict(
            M=M_j,
            A=A_fixed,
            N=N_j,
            amplitude=amp_j,             # fixed 1.0
            L_scale1=Ls1_j,
            kernel=sim_cfg.get("kernel", "rbf"),
            ls_multipliers=ls_mults_j,
            cluster_sd_mult=cluster_sd_mult_j,
            num_clusters=Kc_j,
            seed=seed_j,
            combo_hash=hash_j,
            # balancing knobs
            range_accepted=sim_cfg_base.get("range_accepted", (0.45, 0.55)),
            oversample_factor=sim_cfg_base.get("oversample_factor", 2),
            max_retries=sim_cfg_base.get("max_retries", 25),
        ))

        save_path = _fname(role, amp_j, Ls1_j, seed_j, M_j, A_fixed, N_j, sim_cfg.get("kernel", "rbf"), hash_j, Kc_j)
        payload_path, latents_path, meta_row = make_sim_payload_and_save(
            sim_cfg=sim_cfg,
            save_path=str(save_path),
            valid_set_ratio=tvf_j,
            trainval_fraction=vsr_j,
            random_seed=seed_j,
        )
        meta_row.update({
            "role": role,
            "seed": seed_j,
            "trainval_fraction": float(tvf_j),
            "valid_set_ratio": float(vsr_j),
            "config_json": json.dumps(sim_cfg, default=float),
        })
        test_rows.append(meta_row)
        print(f"Generated {role} dataset {j+1}/{num_testing}: {payload_path}")

    df_test = pd.DataFrame(test_rows)
    Path(test_manifest_csv).parent.mkdir(parents=True, exist_ok=True)
    df_test.to_csv(test_manifest_csv, index=False)

    # Sanity: TRAIN/TEST disjointness by combo_hash
    ok_disjoint = verify_disjoint(df_train["combo_hash"].tolist(), df_test["combo_hash"].tolist())
    if not ok_disjoint:
        print("[warn] TRAIN and TEST hashes overlap! Please check sampling rules.")
    else:
        print("[ok] TRAIN and TEST parameter hashes are disjoint.")

    return df_train, df_test


# ============================================================
# Script entrypoint (ALL critical candidates explicit)
# ============================================================

if __name__ == "__main__":
    # Base knobs (shared; amplitude left at 1.0 inside generator)
    sim_cfg_base = dict(
        kernel="rbf",
        drift_b=0.0,
        jitter=1e-6,
        intercept=0.0,
        logit_noise_sd=0.0,
        # Balancing defaults (you can override here)
        range_accepted=(0.45, 0.55),
        oversample_factor=2,
        max_retries=25,
    )

    # Explicit candidate sets (edit as needed)
    ls_multiplier_candidates = [500.0, 100.0, 0.5, 0.2, 1.0, 2.0, 0.008]# lengthscale fo gp asa  fraction of L_scale1 (avg dist bewteen clusters)
    cluster_sd_mult_candidates = [0.004, 0.002, 0.006, 0.01]##  cluster width as fraction of L_scale1 
    N_candidates = [20, 30, 40, 45]### num snps
    num_clusters_candidates = [2, 3, 4, 5, 6]## num clusters
    data_dir="/lustre/isaac24/scratch/adas23/CodeISMB2026/TaskGeneration/InstructionTuneData/" ##GIVE FULL PATH TO WHERE YOU WANT DATA
    df_train, df_test = generate_clustered_gp_payloads_train_test(
        L_scale1_range=(0.75, 2),  
        num_training=8,
        num_testing=3,
        data_dir=data_dir,
        sim_cfg_base=sim_cfg_base,
        train_manifest_csv= data_dir + "/train_manifest.csv",
        test_manifest_csv= data_dir + "/test_manifest.csv",
        valid_set_ratio_list=[0.2, 0.25, 0.15],
        trainval_fraction_list=[0.7, 0.8, 0.9],
        M_list=[1200, 1400, 1600],
        A_fixed=16,
        ls_multiplier_candidates=ls_multiplier_candidates,
        cluster_sd_mult_candidates=cluster_sd_mult_candidates,
        N_candidates=N_candidates,
        num_clusters_candidates=num_clusters_candidates,
        base_seed=1990,
        rounding=6,
        allow_pair_reuse=True,
    )

    print("Train rows:", len(df_train), "Test rows:", len(df_test))