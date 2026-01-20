import torch
import random
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import Adam, Optimizer, AdamW
from torch.utils.data import Dataset, DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import os, time
import json
import pickle
from tqdm import tqdm
from datetime import datetime
from MultiGpuTraining import (
    _setup_ddp,
    _is_rank0,
    evaluate_on_fixed_test,
    save_tabpfn,
    load_tabpfn,
    TabPFNBatchDataset,
    meta_dataset_collator,
    TabPFNClassifier,
    clone_model_for_evaluation,
)
import numpy as np
import pandas as pd
from torch.optim import Adam, Optimizer
from collections import deque
from pathlib import Path
import shutil
from typing import Optional, Tuple

'''
Rotates training datasets: every num_epochs_before_switch, it deterministically picks a new dataset path from train_df and continues fine-tuning on it without re-initializing model weights.
Freezes preprocessing per dataset: on each switch it (re)fits TabPFN’s ensemble configs + preprocessors once with a global seed, making the forward graph identical on all ranks and stable across steps.
DDP-safe batching: uses PyTorch DDP with per-rank RNG so each GPU draws different in-context batches while gradients are averaged each step. No DistributedSampler is needed.
Periodic eval + save: every num_epochs_before_save, rank-0:
Runs in-distribution eval on the current dataset’s holdout.
Runs cross-dataset eval on a sample (or all) from test_df and reports median metrics (AUC/ACC/F1/LogLoss).
Saves the model (unwraps DDP before serializing) and appends a JSONL row with epoch, rolling train loss, dataset path, and metrics.
Robust metrics: evaluation handles binary vs multiclass AUC correctly (uses probas[:,1] for binary; OVR for multiclass) and normalizes any stray one-hot/object labels to 1-D ints.
Single or multi-GPU: runs unchanged on a single GPU (python RotatingDatasetTrainer.py) or multi-GPU (torchrun ...). If DDP isn’t initialized, it behaves like standard single-process training.
Lightweight logging: rolling loss over recent steps, dataset switch notices, and debug prints for shapes when needed.
'''
def _deterministic_choice(n_items: int, switch_idx: int, global_seed: int) -> int:
    # same index on every rank for a given switch
    rng = np.random.default_rng(global_seed + 17_071 * switch_idx)
    return int(rng.integers(low=0, high=n_items))

# helper: 1-based "middle" index per your spec
def _middle_index_1based(window_len: int) -> int:
    return (window_len + 1)//2 if (window_len % 2 == 1) else (window_len // 2)

# helper: copy a checkpoint to a named best slot
def _promote_checkpoint(src_path: str, dst_basename: str, run_dir: str) -> str:
    """
    Copy src_path -> run_dir/dst_basename atomically.
    Returns the destination path. Does NOT delete any old best; caller decides.
    """
    dst_path = os.path.join(run_dir, dst_basename)
    tmp_path = dst_path + ".tmp"
    shutil.copy2(src_path, tmp_path)
    os.replace(tmp_path, dst_path)  # atomic rename
    return dst_path

def _load_payload(pickle_path: str):
    with open(pickle_path, "rb") as f:
        payload = pickle.load(f)
    X_train, y_train = payload["train"]
    X_val,   y_val   = payload["gradient_signal"]
    X_test,  y_test  = payload["holdout"]
    def _to_1d_labels(y):
        # Convert pandas objects to numpy first (preserve sparse matrices as-is)
        if hasattr(y, "to_numpy"):
            y = y.to_numpy()
        y_np = np.asarray(y)

        # Case A: real 2D (dense) -> collapse
        if y_np.ndim == 2:
            print(f"[Warning] 2D labels detected with shape {y_np.shape}; converting to 1D via argmax/ravel")
            return y_np.ravel() if y_np.shape[1] == 1 else y_np.argmax(axis=1)

        # Case B: 1D object array where each element is a vector (e.g., one-hot row)
        if y_np.ndim == 1 and y_np.dtype == object:
            try:
                y_stacked = np.stack(y_np)  # will become (n, k) if they’re uniform-length arrays
                print(f"[Warning] object-dtype labels stacked to shape {y_stacked.shape}; converting via argmax/ravel")
                return y_stacked.ravel() if y_stacked.shape[1] == 1 else y_stacked.argmax(axis=1)
            except Exception:
                # elements weren’t uniform arrays; fall through
                pass
        return y_np
    y_train = _to_1d_labels(y_train)
    y_val   = _to_1d_labels(y_val)
    y_test  = _to_1d_labels(y_test)
    # -----------------------------------------------
    return (X_train, y_train, X_val, y_val, X_test, y_test)

def _build_finetune_loader_for_dataset(
    classifier: TabPFNClassifier,
    X_train, y_train, X_val, y_val,
    batch_size: int, meta_batch_size: int,
    train_seed_per_rank: int,
):
    ds = TabPFNBatchDataset(
        X_train, y_train, X_val, y_val,
        batch_size=batch_size,
        classifier=classifier,
        seed=train_seed_per_rank,
        preprocessors=None,           # triggers fresh, frozen per-dataset preprocessors
        ensemble_configs=None,
        train_cat_ixs=None
    )
    loader = DataLoader(
        ds,
        batch_size=meta_batch_size,
        collate_fn=meta_dataset_collator,
    )
    # expose for saving/debug
    classifier._finetune_preprocessors     = getattr(ds, "preprocessors", None)
    classifier._finetune_ensemble_configs  = getattr(ds, "ensemble_configs", None)
    classifier._finetune_train_cat_ixs     = getattr(ds, "train_cat_ixs", None)
    return loader, ds


def _evaluate_on_test_frame_median(
    classifier: TabPFNClassifier,
    test_df: pd.DataFrame,
    n_datasets: int,
    eval_config: dict,
    global_seed: int,
    rank: int,
    split: str = "holdout",
    save_csv_path: Optional[str] = None,
):
    """
    Evaluate a finetuned TabPFN classifier across multiple held-out test datasets
    and summarize performance with median metrics.

    Purpose
    -------
    - Given a dataframe of dataset paths (pickle files with the standard payload format),
      this function samples up to `n_datasets` of them, loads each, and evaluates the
      classifier on its holdout split.
    - The evaluation is DDP-aware: only rank 0 performs the work, avoiding redundant runs
      across GPUs. Non-rank-0 processes return None.
    - Metrics are computed with `evaluate_on_fixed_test`, which clones the classifier,
      unwraps DDP if needed, and scores the model on the dataset’s holdout test set.
    - Results are aggregated across datasets:
        * `per_dataset` : list of metric dicts (accuracy, F1, AUC, LogLoss, …) for each dataset.
        * `median`     : element-wise median across all datasets, useful as a robust summary.

    Parameters
    ----------
    classifier : TabPFNClassifier
        The current finetuned model (may be wrapped in DDP).
    test_df : pd.DataFrame
        DataFrame with a column `"path_to_dataset"`, each entry pointing to a test dataset
        pickle file containing keys {"train", "gradient_signal", "holdout"}.
    n_datasets : int
        Maximum number of test datasets to sample for evaluation.
    eval_config : dict
        Configuration dict passed through to `evaluate_on_fixed_test` and
        `clone_model_for_evaluation`.
    global_seed : int
        Global seed for reproducible dataset sampling.
    rank : int
        Current DDP process rank. Only rank 0 evaluates; others return None.
    * split="holdout"  -> uses payload["holdout"]  (X_test, y_test)
    * split="val"      -> uses payload["gradient_signal"] (X_val, y_val)
    Returns
    -------
    dict or None
        On rank 0:
            {
              "median": { "acc": float, "f1_macro": float, "roc_auc_weighted": float, "logloss": float },
              "per_dataset": [ {metrics for dataset 1}, {metrics for dataset 2}, ... ]
            }
        On other ranks: None

    Notes
    -----
    - If `n_datasets` exceeds the number of available datasets in `test_df`, all are used.
    - Sampling is deterministic w.r.t. `global_seed` to ensure the same datasets are
      chosen every run.
    - Datasets that fail evaluation are skipped with a warning.
    """
    # rank-0 only to avoid duplicate work; returns None on other ranks
    if dist.is_initialized() and rank != 0:
        return None
    # deterministic sample of test datasets
    rng = np.random.default_rng(global_seed + 9_001)
    picks = test_df["path_to_dataset"].to_list()
    if len(picks) == 0:
        return None
    if n_datasets <= 0:
        n_datasets = len(picks)
    if n_datasets < len(picks):
        picks = list(rng.choice(picks, size=n_datasets, replace=False))

    per_ds_metrics = []
    csv_rows = []
    for p in picks:
        try:
            Xtr, ytr, Xval, yval, Xte, yte = _load_payload(p)
            if split == "holdout":
                X_eval, y_eval = Xte, yte
            else:
                X_eval, y_eval = Xval, yval
            m = evaluate_on_fixed_test(
                classifier=classifier,
                X_train_full=Xtr, y_train_full=ytr,
                X_test=X_eval, y_test=y_eval,
                epoch_idx=-1,  # not tied to the main loop epoch here
                eval_config=eval_config
            )
            per_ds_metrics.append(m)
            if save_csv_path is not None:
                row_meta = test_df.loc[test_df["path_to_dataset"] == p].iloc[0].to_dict()
                csv_rows.append({
                    **row_meta,
                    "roc_auc_weighted": float(m.get("roc_auc_weighted", float("nan"))),
                    "acc":              float(m.get("acc",              float("nan"))),
                    "logloss":          float(m.get("logloss",          float("nan"))),
                })
        except Exception as e:
            print(f"[Eval] skipping {p}: {e}")

    if not per_ds_metrics:
        return None

    # median across datasets
    meds = {}
    for k in per_ds_metrics[0].keys():
        vals = [d[k] for d in per_ds_metrics if np.isfinite(d[k])]
        if len(vals):
            meds[k] = float(np.median(vals))
        else:
            meds[k] = float("nan")
    if save_csv_path and len(csv_rows):
        try:
            df_out = pd.DataFrame(csv_rows)
            df_out.to_csv(save_csv_path, index=False)
            print(f"[Eval] Saved per-dataset results to {save_csv_path}")
        except Exception as e:
            print(f"[Eval] Could not save per-dataset CSV to {save_csv_path}: {e}")
    return {"median": meds, "per_dataset": per_ds_metrics}

'''
============================= Methods to help keep records of best model for various metrics=========================================
'''
def compute_point_id_roc(
    classifier, X_train, y_train, X_test, y_test, epoch_idx: int, eval_config: dict
) -> tuple[float, dict]:
    """
    Compute *in-distribution* ROC on the current dataset's holdout.
    Returns (roc_auc_weighted, full_metrics_dict).
    """
    m = evaluate_on_fixed_test(
        classifier=classifier,
        X_train_full=X_train, y_train_full=y_train,
        X_test=X_test, y_test=y_test,
        epoch_idx=epoch_idx,
        eval_config=eval_config,
    )
    roc = float(m.get("roc_auc_weighted", float("nan")))
    return roc, m


def compute_point_ood_roc(
    classifier, test_df, n_datasets, eval_config: dict, global_seed: int, rank: int
) -> Tuple[float, Optional[dict]]:
    """
    Compute *out-of-distribution* ROC as the median ROC across datasets from test_df.
    Returns (median_roc_auc_weighted, full_eval_payload_or_None).
    Only rank 0 evaluates; others return (nan, None).
    """
    ood_eval = _evaluate_on_test_frame_median(
        classifier=classifier,
        test_df=test_df,
        n_datasets=n_datasets if (n_datasets is not None and n_datasets > 0) else len(test_df),
        eval_config=eval_config,
        global_seed=global_seed,
        rank=rank,
    )
    if not _is_rank0() or not ood_eval or not ood_eval.get("median"):
        return float("nan"), ood_eval
    roc = float(ood_eval["median"].get("roc_auc_weighted", float("nan")))
    return roc, ood_eval


def checkpoint_at_switch(classifier, run_dir: str, epoch: int, classifier_config: dict) -> str:
    """
    Save a *temporary* checkpoint at the moment of switching datasets.
    This enables 'middle-of-window' promotion for rolling-best models.
    Returns the path to the temp checkpoint.
    """
    tmp_ckpt_path = os.path.join(run_dir, f"tmp_switch_e{epoch}.joblib")
    save_tabpfn(
        classifier,
        path=tmp_ckpt_path,
        classifier_config=classifier_config,
        extra_meta={"epoch": epoch, "note": "temp checkpoint at switch"},
        move_to_cpu_before_save=True,
    )
    return tmp_ckpt_path


def save_and_update_point_bests(
    point_id_roc: float,
    point_ood_roc: float,
    epoch: int,
    tmp_ckpt_path: str,
    best_scores: dict,
    best_paths: dict,
    run_dir: str,
):
    """
    If the new point-ID or point-OOD ROC is better than previous bests,
    copy the temp checkpoint to a named 'best_*_e{epoch}_roc{:.4f}.joblib' file
    and delete the previous best file (if any).
    """
    # best: point-ID
    if np.isfinite(point_id_roc) and (point_id_roc > best_scores["point_id"]):
        new_name = f"best_point_id_e{epoch}_roc{point_id_roc:.4f}.joblib"
        new_path = _promote_checkpoint(tmp_ckpt_path, new_name, run_dir)
        # delete old
        old_path = best_paths.get("point_id")
        if old_path and os.path.exists(old_path) and (old_path != new_path):
            try:
                os.remove(old_path)
            except Exception as _e:
                print(f"[cleanup] Could not remove previous best (point_id) {old_path}: {_e}")
        # update trackers
        best_scores["point_id"] = point_id_roc
        best_paths["point_id"] = new_path

    # best: point-OOD
    if np.isfinite(point_ood_roc) and (point_ood_roc > best_scores["point_ood"]):
        new_name = f"best_point_ood_e{epoch}_roc{point_ood_roc:.4f}.joblib"
        new_path = _promote_checkpoint(tmp_ckpt_path, new_name, run_dir)
        # delete old
        old_path = best_paths.get("point_ood")
        if old_path and os.path.exists(old_path) and (old_path != new_path):
            try:
                os.remove(old_path)
            except Exception as _e:
                print(f"[cleanup] Could not remove previous best (point_ood) {old_path}: {_e}")
        # update trackers
        best_scores["point_ood"] = point_ood_roc
        best_paths["point_ood"] = new_path



def save_and_update_rolling_bests(
    id_roc_queue: deque,
    ood_roc_queue: deque,
    checkpoint_queue: deque,
    Roll_roc: int,
    best_scores: dict,
    best_paths: dict,
    run_dir: str,
) -> Tuple[float, float]:
    """
    If we have a full window (len == Roll_roc), compute rolling means for ID and OOD,
    then promote the *middle* checkpoint of this window when a new best is found.
    Delete the previous best file (if any) after writing the new one.

    Returns (rolling_id_roc, rolling_ood_roc) — NaN if window not full.
    """
    rolling_id_roc = float("nan")
    rolling_ood_roc = float("nan")

    if len(id_roc_queue) == Roll_roc == len(ood_roc_queue) == len(checkpoint_queue):
        # rolling means
        id_vals = [v for v in id_roc_queue if np.isfinite(v)]
        ood_vals = [v for v in ood_roc_queue if np.isfinite(v)]
        if id_vals:
            rolling_id_roc = float(np.mean(id_vals))
        if ood_vals:
            rolling_ood_roc = float(np.mean(ood_vals))

        # middle checkpoint (per your 1-based rule)
        mid_1based = _middle_index_1based(Roll_roc)
        mid_epoch, mid_ckpt = list(checkpoint_queue)[mid_1based - 1]

        # rolling-ID
        if np.isfinite(rolling_id_roc) and (rolling_id_roc > best_scores["rolling_id"]):
            new_name = f"best_rolling_id_e{mid_epoch}_roc{rolling_id_roc:.4f}.joblib"
            new_path = _promote_checkpoint(mid_ckpt, new_name, run_dir)
            old_path = best_paths.get("rolling_id")
            if old_path and os.path.exists(old_path) and (old_path != new_path):
                try:
                    os.remove(old_path)
                except Exception as _e:
                    print(f"[cleanup] Could not remove previous best (rolling_id) {old_path}: {_e}")
            best_scores["rolling_id"] = rolling_id_roc
            best_paths["rolling_id"] = new_path

        # rolling-OOD
        if np.isfinite(rolling_ood_roc) and (rolling_ood_roc > best_scores["rolling_ood"]):
            new_name = f"best_rolling_ood_e{mid_epoch}_roc{rolling_ood_roc:.4f}.joblib"
            new_path = _promote_checkpoint(mid_ckpt, new_name, run_dir)
            old_path = best_paths.get("rolling_ood")
            if old_path and os.path.exists(old_path) and (old_path != new_path):
                try:
                    os.remove(old_path)
                except Exception as _e:
                    print(f"[cleanup] Could not remove previous best (rolling_ood) {old_path}: {_e}")
            best_scores["rolling_ood"] = rolling_ood_roc
            best_paths["rolling_ood"] = new_path

    return rolling_id_roc, rolling_ood_roc


def append_history_row(
    history_list: list,
    history_path: str,
    *,
    epoch: int,
    cur_dataset: str,
    point_id_test_roc: float,
    point_ood_test_roc: float,
    rolling_id_test_roc: float,
    rolling_ood_test_roc: float,
    avg_train_loss_recent: float,
):
    """
    Append a switch-time record to in-memory history and write-through to JSONL on disk.
    """
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "event": "switch",
        "epoch": int(epoch),
        "cur_dataset": str(cur_dataset),
        "point_id_test_roc": float(point_id_test_roc),
        "point_ood_test_roc": float(point_ood_test_roc),
        "rolling_id_test_roc": float(rolling_id_test_roc),
        "rolling_ood_test_roc": float(rolling_ood_test_roc),
        "avg_train_loss_recent": float(avg_train_loss_recent),
    }
    history_list.append(row)
    with open(history_path, "a") as f:
        f.write(json.dumps(row) + "\n")





if __name__ == "__main__":
    try:
        '''=================================================== Setup & config  begin==================================================='''
        base_dir = "/nfs/home/adas23/projects/MakeGPBasedDatsest/saved_models"
        config = {
            # Sets the computation device ('cuda' for GPU if available, otherwise 'cpu').
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            # A seed for random number generators to ensure that data shuffling, splitting,
            # and model initializations are reproducible.
            "random_seed": 1994,
            # During training/evaluation, this is the number of samples from the training set given to the
            # model as context before it makes predictions on the test set.
            "n_inference_context_samples": 10000, ##config batch size is where this is really controlled.
        }
        config["finetuning"] = {
            # The total number of passes through the entire fine-tuning dataset.
            "epochs": 150,
            # A small learning rate is crucial for fine-tuning to avoid catastrophic forgetting.
            "learning_rate": 1e-5,
            "weight_decay": 1e-2,
            # Meta Batch size for finetuning, i.e. how many datasets per batch. Must be 1 currently.
            "meta_batch_size": 1,}
        local_rank = _setup_ddp()
        if local_rank is not None:
            config["device"] = f"cuda:{local_rank}" 
        rank = dist.get_rank() if dist.is_initialized() else 0
        train_df = pd.read_csv("/nfs/home/adas23/projects/MakeGPBasedDatsest/gp_payloads/train_manifest.csv")   # must have 'path_to_dataset'
        test_df  = pd.read_csv("/nfs/home/adas23/projects/MakeGPBasedDatsest/gp_payloads/test_manifest.csv")    # must have 'path_to_dataset'
        print(f'There are {len(train_df)} training datasets and {len(test_df)} test datasets available .')
        Roll_roc = 5  # e.g., compute rolling averages over the last 5 dataset switches
        ROLL_N = 50 ##number of steps through which rolling loss is computed
        # ======== NEW: switching / saving schedules ========
        num_epochs_total          = config["finetuning"]["epochs"]                  # total epochs budget
        num_epochs_before_switch  = 8                                               # e.g., rotate dataset every 2 epochs
        num_epochs_before_save    = 2                                             # e.g., save/eval every 2 epochs
        n_eval_datasets           = -1                                           # how many test datasets to evaluate, just evaluate all of them 
        classifier_config = {
            "ignore_pretraining_limits": True,
            "device": config["device"],
            "n_estimators": 8,
            "random_state": config["random_seed"],
            "inference_precision": torch.float32,
        }
        '''=================================================== Setup & config  complete==================================================='''
        run_dir = os.path.join(base_dir, f"ModelsFromRotatingDatsetTrainer/{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        assert "path_to_dataset" in train_df.columns, "train_df must have column 'path_to_dataset'"
        assert "path_to_dataset" in test_df.columns,  "test_df must have column 'path_to_dataset'"
        # ========================= [PHASE A] GLOBAL SEED =========================
        # Same seed on ALL ranks to make data building (download/shuffle/splits) identical.
        global_seed = int(config["random_seed"])
        random.seed(global_seed)
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)
        os.environ["GLOBAL_SEED"] = str(global_seed)

        
        # Keep your classifier as-is (do NOT reinitialize variables when switching datasets)
        
        classifier = TabPFNClassifier(
            **classifier_config, fit_mode="batched", differentiable_input=False
        )
        classifier._initialize_model_variables()  # keep this once at start; do not call again on switches

        if local_rank is not None:
            classifier.model_.to(local_rank)
            classifier.model_ = DDP(
                classifier.model_,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False
            )
        ### setting up adam optimizer
        # config knobs
        wd = config["finetuning"].get("weight_decay", 1e-4)
        lr = config["finetuning"]["learning_rate"]

        decay, no_decay = [], []
        for n, p in classifier.model_.named_parameters():
            if not p.requires_grad:
                continue
            # don't decay bias or LayerNorm/BatchNorm scale (1D params)
            (no_decay if p.ndim == 1 or n.endswith(".bias") else decay).append(p)
        optimizer = AdamW(
            [{"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
        )
        loss_function = torch.nn.CrossEntropyLoss()
        # Per-rank seed used for batch sampling; we’ll bump it per switch so loaders aren’t identical each switch
        base_train_seed = global_seed + rank * 100_003

        # ======== NEW: tracking & logs ========
        best_paths = { "point_ood": None,
            "point_id": None,
            "rolling_ood": None,
            "rolling_id": None,}
        best_scores = {
            "point_ood": -float("inf"),
            "point_id": -float("inf"),
            "rolling_ood": -float("inf"),
            "rolling_id": -float("inf"),
        }
        history = []  # holds dicts of metrics/paths/timestamps
        rolling_losses = []  # to compute average train loss over recent N steps
        id_roc_queue  = deque(maxlen=Roll_roc)   # per-switch point-ID ROC
        ood_roc_queue = deque(maxlen=Roll_roc)   # per-switch point-OOD ROC
        checkpoint_queue = deque()  # no maxlen; we delete evicted file when we push a new one
        history_path = os.path.join(run_dir, "history.jsonl")

        # ======== NEW: initial dataset build ========
        switch_idx = 0 ## makes sure every epoch has a different seed for sampling 
        dataset_idx = _deterministic_choice(len(train_df), switch_idx, global_seed)
        cur_path = train_df.iloc[dataset_idx]["path_to_dataset"]
        X_train, y_train, X_val, y_val, X_test, y_test = _load_payload(cur_path)
        config["finetuning"]["batch_size"] = int(min(config["n_inference_context_samples"], len(y_train), 600))  # dasanirb just added something to control the batch size
        # Build loader with fresh frozen preprocessors (identical on every rank)
        dataloader, _ds = _build_finetune_loader_for_dataset(
            classifier,
            X_train, y_train, X_val, y_val,
            batch_size=config["finetuning"]["batch_size"],
            meta_batch_size=config["finetuning"]["meta_batch_size"],
            train_seed_per_rank=base_train_seed + 10_000 * switch_idx
        )
        if _is_rank0():
            init_path = os.path.join(run_dir, "model_init_e0.joblib")
            save_tabpfn(
                classifier,
                path=init_path,
                classifier_config=classifier_config,
                extra_meta={"epoch": 0, "note": "initial snapshot before any updates"},
                move_to_cpu_before_save=True,
            )
        # ======== Finetuning loop with rotation ========
        for epoch in range(num_epochs_total):
            if (epoch > 0) and (epoch % num_epochs_before_switch == 0):
                # ------- pick new dataset (deterministic across ranks) -------
                switch_idx += 1
                dataset_idx = _deterministic_choice(len(train_df), switch_idx, global_seed)
                cur_path = train_df.iloc[dataset_idx]["path_to_dataset"]

                # load payload and rebuild loader with frozen, per-dataset preprocessing
                X_train, y_train, X_val, y_val, X_test, y_test = _load_payload(cur_path)
                print(f'----- Switching rank {rank}, new training data shape (samples X features) of data is {X_train.shape} , and labels are of shape {y_train.shape} ')

                dataloader, _ds = _build_finetune_loader_for_dataset(
                    classifier,
                    X_train, y_train, X_val, y_val,
                    batch_size=config["finetuning"]["batch_size"],
                    meta_batch_size=config["finetuning"]["meta_batch_size"],
                    train_seed_per_rank=base_train_seed + 10_000 * switch_idx,
                )

                # keep ranks in lockstep at switch
                if dist.is_initialized():
                    dist.barrier(device_ids=[local_rank])

                # ------- SWITCH-TIME METRICS + TEMP CKPT (WINDOWED) + BEST PROMOTIONS + HISTORY (rank-0 only) -------
                if _is_rank0():
                    # 1) point-ID ROC on current dataset (before training on it this epoch)--- for evaluating point_id_roc, the train_df is used, test part of the data, val part is already used for gradient updates 
                    point_id_roc, _cur_id_metrics = compute_point_id_roc(
                        classifier, X_train, y_train, X_test, y_test,
                        epoch_idx=epoch, eval_config=classifier_config
                    )

                    # 2) point-OOD ROC across all test datasets (median)--- ##for evaluating point_ood_roc, test_df is uses, the hold-out part of the dataset is used, the val part is never touched for any evaluation  
                    point_ood_roc, _cur_ood_eval = compute_point_ood_roc(
                        classifier, test_df, n_datasets=len(test_df),
                        eval_config=classifier_config, global_seed=global_seed, rank=rank
                    )

                    # --- maintain a disk window of only the last Roll_roc switch checkpoints ---
                    if len(checkpoint_queue) >= Roll_roc:
                        old_epoch, old_path = checkpoint_queue.popleft()  # <-- remove from deque
                        try:
                            if os.path.exists(old_path):
                                os.remove(old_path)  # <-- delete the evicted file
                        except Exception as _e:
                            print(f"[cleanup] Could not remove evicted checkpoint {old_path}: {_e}")

                    # temp checkpoint for THIS switch (enables "middle-of-window" promotion for rolling bests)
                    tmp_ckpt_path = checkpoint_at_switch(classifier, run_dir, epoch, classifier_config)

                    # append new checkpoint to the window
                    checkpoint_queue.append((epoch, tmp_ckpt_path))

                    # queues for rolling window (metrics use maxlen so no manual eviction needed there)
                    id_roc_queue.append(point_id_roc)
                    ood_roc_queue.append(point_ood_roc)

                    # 3) update bests for point metrics (2 models)
                    save_and_update_point_bests(
                        point_id_roc=point_id_roc,
                        point_ood_roc=point_ood_roc,
                        epoch=epoch,
                        tmp_ckpt_path=tmp_ckpt_path,
                        best_scores=best_scores,
                        best_paths=best_paths,
                        run_dir=run_dir,
                    )

                    # 4) update bests for rolling metrics (2 models, saved from the *middle* of the last Roll_roc switches)
                    rolling_id_roc, rolling_ood_roc = save_and_update_rolling_bests(
                        id_roc_queue=id_roc_queue,
                        ood_roc_queue=ood_roc_queue,
                        checkpoint_queue=checkpoint_queue,  # now holds only last Roll_roc on disk
                        Roll_roc=Roll_roc,
                        best_scores=best_scores,
                        best_paths=best_paths,
                        run_dir=run_dir,
                    )

                    # history row after every switch (no model save here)
                    avg_train_loss = float(np.mean(rolling_losses)) if len(rolling_losses) else float("nan")
                    append_history_row(
                        history_list=history,
                        history_path=history_path,
                        epoch=epoch,
                        cur_dataset=cur_path,
                        point_id_test_roc=point_id_roc,
                        point_ood_test_roc=point_ood_roc,
                        rolling_id_test_roc=rolling_id_roc,
                        rolling_ood_test_roc=rolling_ood_roc,
                        avg_train_loss_recent=avg_train_loss,
                    )

            progress_bar = tqdm(dataloader, desc=f"[{cur_path}] Epoch {epoch+1}")
            for (X_train_batch, X_test_batch, y_train_batch, y_test_batch, cat_ixs, confs) in progress_bar:
                if isinstance(confs, list) and len(confs) == 1 and isinstance(confs[0], list):
                    confs = confs[0]
                optimizer.zero_grad()
                classifier.fit_from_preprocessed(X_train_batch, y_train_batch, cat_ixs, confs)
                logits = classifier.forward(X_test_batch, return_logits=True)
                loss = loss_function(logits, y_test_batch[0].to(config["device"]))
                loss.backward()
                optimizer.step()

                rolling_losses.append(float(loss.item()))
                if len(rolling_losses) > ROLL_N:
                    rolling_losses.pop(0)
                progress_bar.set_postfix(loss=f"{loss.item():.4f}", ds=os.path.basename(cur_path))

        if _is_rank0():
            final_path = os.path.join(run_dir, f"model_final_e{num_epochs_total}.joblib")
            save_tabpfn(
                classifier,
                path=final_path,
                classifier_config=classifier_config,
                extra_meta={"epoch": num_epochs_total, "note": "final model at end of all epochs"},
                move_to_cpu_before_save=True,
            )
    finally:
        if dist.is_initialized():
            print(f"[rank {dist.get_rank()}] device={config['device']}, steps/epoch={len(dataloader)}")
            dist.barrier(device_ids=[local_rank])
            if _is_rank0():
                print("DDP training complete.")
            dist.destroy_process_group() 