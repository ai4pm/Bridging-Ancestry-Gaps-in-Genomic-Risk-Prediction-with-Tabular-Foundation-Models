import os, re, json, time, platform
import sklearn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import copy
import contextlib, tempfile
from datetime import datetime
import torch
from RotatingDatasetTrainer import _evaluate_on_test_frame_median, _load_payload
from MultiGpuTraining import (
    _setup_ddp,
    _is_rank0,
    evaluate_on_fixed_test,
    TabPFNBatchDataset,
    meta_dataset_collator,
    TabPFNClassifier,
    clone_model_for_evaluation,
)
from PostRotatingDatasetTrain import load_tabpfn_local
import joblib
import torch.distributed as dist


def export_model_ood_perf(
    model_path: str,
    test_df: pd.DataFrame,
    csv_path: str,
    *,
    n_datasets: int = -1,           # <=0 => use all
    split: str = "holdout",         # or "val"
) -> Optional[Dict[str, Any]]:
    """
    Load a single saved model snapshot (e.g., model_init_e0.joblib),
    evaluate on the given test_df across datasets, and write a CSV with
    per-dataset metrics to `csv_path`. Returns the dict from
    _evaluate_on_test_frame_median (median + per_dataset) or None.
    """
    # 1) load classifier + meta + device
    clf = None
    meta = {}
    dev  = "cpu"

    try:
        # Preferred local helper (if you have it)
        clf, meta, dev = load_tabpfn_local(model_path)  # returns (classifier, meta, device)
    except NameError:
        # Fallback to the original loader
        clf, meta = load_tabpfn(model_path)
        # Best-effort device (don’t overthink it; you can inspect later if needed)
        dev = (meta.get("classifier_config", {}) or {}).get("device", "cpu")

    # 2) eval config + seed
    eval_config = (meta.get("classifier_config", {}) or {}).copy()
    eval_config["device"] = str(dev)
    global_seed = int(eval_config.get("random_state", 1994))

    # 3) call your median evaluator with CSV dump enabled
    out = _evaluate_on_test_frame_median(
        classifier=clf,
        test_df=test_df,
        n_datasets=n_datasets,
        eval_config=eval_config,
        global_seed=global_seed,
        rank=0,                 # standalone helper runs only on rank 0
        split=split,
        save_csv_path=csv_path, # <-- this writes the per-dataset rows
    )
    return out

if __name__ == "__main__":
    model_path = '/lustre/isaac24/scratch/adas23/saved_models/ModelsFromRotatingDatsetTrainer/20251006_010121/switch2_lr2e-05_wd0.001_epochs150__BEST/model_init_e0.joblib'
    test_gp_data_df ='/lustre/isaac24/scratch/adas23/gp_payloads/test_manifest.csv'
    test_gp_data_df = pd.read_csv(test_gp_data_df)
    export_model_ood_perf(model_path,test_df=test_gp_data_df,csv_path='/lustre/isaac24/scratch/adas23/gp_payloads/no_train_ood_performance.csv')