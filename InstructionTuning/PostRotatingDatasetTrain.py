import os, re, json, time, platform
import sklearn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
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
import joblib
import torch.distributed as dist

_BEST_PAT = re.compile(
    r"^best_(?P<metric>point_id|point_ood|rolling_id|rolling_ood)"
    r"_e(?P<epoch>\d+)_roc(?P<roc>\d+\.\d+)\.joblib$"
)


def save_tabpfn(
    model,
    path: str = "best_tabpfn.joblib",
    *,
    classifier_config: Optional[dict] = None,
    extra_meta: Optional[dict] = None,
    move_to_cpu_before_save: bool = True,
):
    """
    Save a DDP-safe snapshot:
      - clone via clone_model_for_evaluation (unwraps DDP, clean object)
      - move to CPU
      - serialize only the clean clone + meta
    """
    eval_cfg = dict(classifier_config or {})
    eval_cfg["device"] = "cpu"

    # --- IMPORTANT: some versions require model_class; support both signatures ---
    try:
        clean = clone_model_for_evaluation(model, eval_cfg, model_class=TabPFNClassifier)
    except TypeError:
        # older signature: (model, eval_cfg, TabPFNClassifier)
        clean = clone_model_for_evaluation(model, eval_cfg, TabPFNClassifier)

    try:
        if hasattr(clean, "model_"):
            clean.model_.to("cpu")
        clean.device = torch.device("cpu")
    except Exception:
        pass

    saved_device = str(getattr(model, "device", "cpu"))
    meta = {
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "sklearn": sklearn.__version__,
        "saved_device_original": saved_device,
        "classifier_config": classifier_config or {},
    }
    if extra_meta:
        meta.update(extra_meta)

    joblib.dump({"model": clean, "meta": meta}, path, compress=3)
    print(f"✅ Saved TabPFN model to {path} (DDP-safe, on CPU)")

def _parse_best_filename(fname: str) -> Tuple[str, int, float]:
    """
    Returns (metric, epoch, roc) if this is a 'best_*_e{epoch}_roc{:.4f}.joblib' file; else raises ValueError.
    """
    m = _BEST_PAT.match(fname)
    if not m:
        raise ValueError("not a best_* file")
    metric = m.group("metric")
    epoch = int(m.group("epoch"))
    roc = float(m.group("roc"))
    return metric, epoch, roc


def plan_cleanup(run_dir: str) -> Dict[str, List[str]]:
    """
    DRY-RUN: decide which files to keep/delete and print the plan.

    Keeps:
      - one file per metric with the highest ROC from the 'best_*_e{epoch}_roc{:.4f}.joblib' family
      - model_init_*.joblib
      - model_final_*.joblib

    Deletes:
      - everything else ending with .joblib in run_dir (e.g., tmp_switch_*.joblib, older best_* files)

    Returns:
      {"keep": [...paths...], "delete": [...paths...]}
    """
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run_dir does not exist: {run_dir}")

    # Optional: read history.jsonl (not strictly needed for cleanup, but we validate presence)
    hist_path = os.path.join(run_dir, "history.jsonl")
    if os.path.exists(hist_path):
        try:
            with open(hist_path, "r") as f:
                _ = f.readline()  # just to ensure it's readable
        except Exception as e:
            print(f"[warn] Could not read history.jsonl: {e}")

    # Collect joblib files
    files = [f for f in os.listdir(run_dir) if f.endswith(".joblib")]
    paths = [os.path.join(run_dir, f) for f in files]

    # Identify init/final models
    init_files = [p for p in paths if os.path.basename(p).startswith("model_init_")]
    final_files = [p for p in paths if os.path.basename(p).startswith("model_final_")]

    keep = set(init_files + final_files)

    # Among best_* files, keep the single highest-ROC per metric
    # If equal ROC appears twice (shouldn’t), we keep the one with the larger epoch.
    best_candidates: Dict[str, Tuple[str, int, float]] = {}  # metric -> (path, epoch, roc)

    for p in paths:
        fname = os.path.basename(p)
        try:
            metric, epoch, roc = _parse_best_filename(fname)
        except ValueError:
            continue
        cur = best_candidates.get(metric)
        if (cur is None) or (roc > cur[2]) or (roc == cur[2] and epoch > cur[1]):
            best_candidates[metric] = (p, epoch, roc)

    for metric, (path, epoch, roc) in best_candidates.items():
        keep.add(path)

    # Everything else is deletable
    delete = sorted(set(paths) - keep)

    # Pretty print the plan
    print("\n[cleanup plan]")
    print("KEEP:")
    for p in sorted(keep):
        print("  -", os.path.basename(p))
    print("DELETE:")
    for p in delete:
        print("  -", os.path.basename(p))

    return {"keep": sorted(keep), "delete": delete}


def apply_cleanup(plan: Dict[str, List[str]]) -> None:
    """
    Executes the deletion plan produced by `plan_cleanup`.
    Prints a short summary and deletes files listed under plan["delete"].
    """
    keep = plan.get("keep", [])
    delete = plan.get("delete", [])

    print(f"\n[cleanup] Will keep {len(keep)} files and delete {len(delete)} files.")
    for p in delete:
        try:
            os.remove(p)
        except FileNotFoundError:
            # already gone, fine
            pass
        except Exception as e:
            print(f"[cleanup] Could not delete {p}: {e}")
    print("[cleanup] Done.")

'''================================================================== End cleanup utilities =================================================================='''

'''================================================================== Start, if models saved with ddp rectify and resaver them into the run dir =================================================================='''
@contextlib.contextmanager
def _single_process_pg():
    """
    Start a single-process process group (gloo) so that unpickling DDP objects works.
    Tears it down on exit.
    """
    initialized_before = dist.is_initialized()
    if not initialized_before:
        # init a trivial single-process group
        tmpdir = tempfile.mkdtemp(prefix="pg_init_")
        init_method = f"file://{os.path.join(tmpdir, 'shared_init')}"
        dist.init_process_group(backend="gloo", init_method=init_method, rank=0, world_size=1)
    try:
        yield
    finally:
        if not initialized_before and dist.is_initialized():
            dist.destroy_process_group()

def _unwrap_if_ddp(model_obj):
    # If the classifier has model_ and it is DDP, unwrap to .module
    try:
        from torch.nn.parallel import DistributedDataParallel as DDP
        if hasattr(model_obj, "model_") and isinstance(model_obj.model_, DDP):
            model_obj.model_ = model_obj.model_.module
    except Exception:
        pass
    return model_obj

def resave_ddp_safe(src_path: str, dst_path: Optional[str] = None):
    """
    Load a possibly DDP-tainted checkpoint by creating a 1-proc PG,
    unwrap any DDP, then re-save with the new DDP-safe save_tabpfn().
    """
    if dst_path is None:
        dst_path = src_path  # overwrite in place

    print(f"[resave] processing {src_path} -> {dst_path}")
    with _single_process_pg():
        payload = joblib.load(src_path)
        model = payload["model"]
        meta  = payload.get("meta", {})
        clf_cfg = meta.get("classifier_config", {}) or {}

        model = _unwrap_if_ddp(model)

        # Re-save clean using the new save_tabpfn (will clone to CPU and strip DDP safely)
        save_tabpfn(
            model,
            path=dst_path,
            classifier_config=clf_cfg,
            extra_meta={k:v for k,v in meta.items() if k != "classifier_config"},
            move_to_cpu_before_save=True,
        )
    print(f"[resave] done: {dst_path}")

def resave_run_dir_ddp_safe(run_dir: str):
    """
    Apply resave_ddp_safe to the canonical models in a run directory.
    """
    import torch.distributed as dist
    jobs = [f for f in os.listdir(run_dir) if f.endswith(".joblib")]
    targets = [os.path.join(run_dir, f) for f in jobs
               if f.startswith(("model_final_", "best_point_id_", "best_point_ood_",
                                "best_rolling_id_", "best_rolling_ood_"))]
    for p in targets:
        resave_ddp_safe(p)  # overwrite in place

'''================================================================== Start Evaluate saved models on heldout data =================================================================='''

def _get_local_eval_device() -> torch.device:
    """
    Choose a safe local device for offline eval:
      - If DDP is initialized, use the current CUDA device for this rank.
      - Else if CUDA is available, use cuda:0.
      - Else fall back to CPU.
    """
    if torch.distributed.is_initialized():
        # use the local CUDA device already set by your launcher/setup
        lr = os.environ.get("LOCAL_RANK")
        if lr is not None and torch.cuda.is_available():
            dev = torch.device(f"cuda:{int(lr)}")
            torch.cuda.set_device(dev)
            return dev
    # single-process (no DDP)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")



def load_tabpfn_local(path: str):
    """
    Load a TabPFN .joblib and move it to a *locally safe* device for offline eval.
    Does NOT wrap with DDP. It only sets model tensors to the chosen device.
    """
    print(f'loading model from {path} to local eval device ...')
    payload = joblib.load(path)
    print(f'Completed loading model from {path} to local eval device ...')
    model = payload["model"]
    meta  = payload.get("meta", {})
    #================ Deconstruct payload Debugging begin =================
    print("\n=== DEBUG: payload snapshot ===")
    print("payload keys:", list(payload.keys()))
    print("types: model=", type(payload.get("model", None)), " meta=", type(payload.get("meta", None)))
    print("meta keys:", list(meta.keys()))
    print("meta.classifier_config:", meta.get("classifier_config", {}))
    print("meta.saved_device_original:", meta.get("saved_device_original", None))

    print("model type:", type(model))
    print("model attrs:", [a for a in ["model_", "device", "_finetune_preprocessors", "_finetune_ensemble_configs", "_finetune_train_cat_ixs"] if hasattr(model, a)])

    if hasattr(model, "model_"):
        print("model.model_ type:", type(model.model_))
        # try to detect DDP wrapper
        try:
            from torch.nn.parallel import DistributedDataParallel as DDP
            print("isinstance(model.model_, DDP)?", isinstance(model.model_, DDP))
            if isinstance(model.model_, DDP):
                print("DDP device_ids:", getattr(model.model_, "device_ids", None))
                print("DDP output_device:", getattr(model.model_, "output_device", None))
                print("DDP process_group attr:", hasattr(model.model_, "process_group"))
        except Exception as _e:
            print("DDP import/inspect failed:", _e)

    print("torch.distributed.is_available:", torch.distributed.is_available())
    print("torch.distributed.is_initialized:", torch.distributed.is_initialized())
    print("LOCAL_RANK env:", os.environ.get("LOCAL_RANK"))

    print("=== END DEBUG payload snapshot ===\n")

    dev   = _get_local_eval_device()
    try:
        if hasattr(model, "model_"):
            model.model_.to(dev)
        model.device = dev
    except Exception as e:
        print(f"[warn] could not move model to {dev}: {e}")
    return model, meta, dev



_BEST_ONE_RE = re.compile(
    r"^best_(point_id|point_ood|rolling_id|rolling_ood)_e(\d+)_roc(\d+\.\d+)\.joblib$"
)

def _pick_single(path_list, prefix):
    """Return the single .joblib file whose basename starts with `prefix`, else None."""
    cand = [p for p in path_list if os.path.basename(p).startswith(prefix)]
    return cand[0] if cand else None


def _resolve_best_hpo_run_dir(parent_dir: str) -> str:
    """
    Inside `parent_dir` (the HPO main_run_dir), pick the best trial directory.
    Preference order:
      1) Exactly one subdir that ends with '__BEST'  -> return it.
      2) If multiple '__BEST' exist: raise.
      3) If none exist: raise with a helpful message.
    """
    if not os.path.isdir(parent_dir):
        raise FileNotFoundError(f"HPO parent dir not found: {parent_dir}")

    subdirs = [os.path.join(parent_dir, d) for d in os.listdir(parent_dir)
               if os.path.isdir(os.path.join(parent_dir, d))]
    bests = [d for d in subdirs if d.endswith("__BEST")]

    if len(bests) == 1:
        return bests[0]
    elif len(bests) > 1:
        raise RuntimeError(f"Multiple '__BEST' run dirs found under {parent_dir}: {bests}")
    else:
        raise RuntimeError(
            f"No '__BEST' run dir found under {parent_dir}. "
            f"Make sure the HPO finished and marked the winner with '__BEST'."
        )


def evaluate_models_in_run(
    run_dir: str,
    test_df: pd.DataFrame,
    n_datasets: int = -1,
    split: str = "val",
    is_hpo: bool = False,
) -> Optional[Dict[str, dict]]:
    """
    Evaluate the 6 canonical models in `run_dir` on `test_df`, using the evaluation
    split you choose.

    Assumptions
    -----------
    - Directory contains at most one file for each of the following:
        * "model_init_*.joblib"     (initial snapshot)
        * "model_final_*.joblib"    (final snapshot)
        * "best_point_id_*.joblib"
        * "best_point_ood_*.joblib"
        * "best_rolling_id_*.joblib"
        * "best_rolling_ood_*.joblib"
    - Each .joblib was saved via `save_tabpfn`, embedding the `classifier_config`
      under payload["meta"]["classifier_config"].
    - We use `classifier_config["random_state"]` as the global seed for sampling,
      and pass `classifier_config` through as `eval_config`.

    Parameters
    ----------
    run_dir : str
        Path to the run directory with saved .joblib snapshots.
    test_df : pd.DataFrame
        DataFrame with a column "path_to_dataset" (payload pickle paths).
    n_datasets : int, default -1
        If >0, sample at most this many datasets from `test_df`. If <=0, use all.
    split : {"val","holdout"}, default "val"
        Which split of each payload to evaluate against:
          - "val"      -> payload["gradient_signal"]
          - "holdout"  -> payload["holdout"]

    Returns
    -------
    dict or None
        On rank 0, returns a dict mapping model label -> evaluation output:
            {
              "model_init": {...},
              "model_final": {...},
              "best_point_id": {...},
              "best_point_ood": {...},
              "best_rolling_id": {...},
              "best_rolling_ood": {...},
            }
        On non-rank-0 in DDP, returns None.

    Notes
    -----
    - Pretty-prints a compact table with median metrics (Acc/F1/ROC/LogLoss) for
      each model.
    - Gracefully skips any model that fails to load/evaluate.
    """
    if split not in ("val", "holdout"):
        raise ValueError(f"split must be 'val' or 'holdout', got: {split}")

    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run_dir not found: {run_dir}")
    if is_hpo:
        # Treat `run_dir` as the HPO main_run_dir containing many trial dirs.
        run_dir = _resolve_best_hpo_run_dir(run_dir)

    # discover candidates
    all_jobs = [os.path.join(run_dir, f) for f in os.listdir(run_dir) if f.endswith(".joblib")]

    # canonical names -> files (each optional)
    files = {
        "model_init": _pick_single(all_jobs, "model_init_"),
        "model_final": _pick_single(all_jobs, "model_final_"),
        "best_point_id": _pick_single(all_jobs, "best_point_id_"),
        "best_point_ood": _pick_single(all_jobs, "best_point_ood_"),
        "best_rolling_id": _pick_single(all_jobs, "best_rolling_id_"),
        "best_rolling_ood": _pick_single(all_jobs, "best_rolling_ood_"),
    }

    # Evaluate each present model
    results: Dict[str, dict] = {}
    print(f"\n[Evaluate models in run]")
    print(f"  run_dir       : {run_dir}")
    print(f"  split         : {split}")
    print(f"  test_df size  : {len(test_df)} datasets")
    print(f"  n_datasets    : {'ALL' if n_datasets <= 0 else n_datasets}\n")

    print(f"{'MODEL':<20} {'ACC_med':>8} {'F1_med':>8} {'ROC_med':>8} {'LogLoss_med':>11}  FILE")
    print("-" * 96)
    rows = []
    for label, path in files.items():
        if path is None:
            continue
        try:
            clf, meta, dev = load_tabpfn_local(path)         # <-- 3 returns
            eval_config = (meta.get("classifier_config", {}) or {}).copy()
            eval_config["device"] = str(dev)                 # <-- honor the chosen local device
            print(f"for {path}  , eval_config is {eval_config}.\n")
            # fallback: seed from config; if absent, default deterministic fallback
            global_seed = int(eval_config.get("random_state", 1994))
            csv_path = os.path.join(run_dir, f"{label}_ood_perf.csv")
            out = _evaluate_on_test_frame_median(
                classifier=clf,
                test_df=test_df,
                n_datasets=n_datasets,
                eval_config=eval_config,
                global_seed=global_seed,
                rank=0,               # this function only runs on rank 0
                split=split,          # <-- use requested split
                save_csv_path=csv_path, 
            )
            if out is None:
                continue

            med = out["median"]
            acc = med.get("acc", float("nan"))
            f1m = med.get("f1_macro", float("nan"))
            roc = med.get("roc_auc_weighted", float("nan"))
            ll  = med.get("logloss", float("nan"))
            rows.append({
                "MODEL": label,
                "roc_auc_weighted": round(med.get("roc_auc_weighted", float("nan")), 4),
                "acc": round(med.get("acc", float("nan")), 4),
                "logloss": round(med.get("logloss", float("nan")), 4),
            })
            results[label] = out

            print(f"{label:<20} {acc:8.4f} {f1m:8.4f} {roc:8.4f} {ll:11.4f}  {os.path.basename(path)}")
        except Exception as e:
            print(f"[Evaluate] {label}: failed on {os.path.basename(path)}: {e}")
    if rows:
        df = pd.DataFrame(rows, columns=["MODEL", "roc_auc_weighted", "acc", "logloss"])
        print("\n", df.to_string(index=False))
    return results


if __name__ == "__main__":
    ##=============================== in case too many extra models have been saved.. cleanup
    # run_dir = "/nfs/home/adas23/projects/MakeGPBasedDatsest/saved_models/ModelsFromRotatingDatsetTrainer/20251002_001646"
    # plan = plan_cleanup(run_dir)
    # print(plan)
    # # 2) Execute:
    # apply_cleanup(plan)
    ##================================ reave mdoels saved with ddp
    # run_dir =  "/nfs/home/adas23/projects/MakeGPBasedDatsest/saved_models/ModelsFromRotatingDatsetTrainer/20251002_001646"
    # resave_run_dir_ddp_safe(run_dir)
    ##=============================== evaluate the models on heldout data
    # run_dir = "/nfs/home/adas23/projects/MakeGPBasedDatsest/saved_models/ModelsFromRotatingDatsetTrainer/20251002_214720"
    # # run_dir =  "/nfs/home/adas23/projects/MakeGPBasedDatsest/saved_models/ModelsFromRotatingDatsetTrainer/20251001_032845"
    # test_df  = pd.read_csv("/nfs/home/adas23/projects/MakeGPBasedDatsest/gp_payloads/test_manifest.csv")    # must have 'path_to_dataset'
    # evaluate_models_in_run(run_dir, test_df, n_datasets=-1)
    ##============================== HPO RUN-DIR evaluate the models on heldout data ==================================================================
    run_dir = '/nfs/home/adas23/projects/MakeGPBasedDatsest/saved_models/ModelsFromRotatingDatsetTrainer/20251012_214033/'
    test_df  = pd.read_csv("/nfs/home/adas23/projects/MakeGPBasedDatsest/clustered_gp_payloads/test_manifest.csv")    # must have 'path_to_dataset'
    evaluate_models_in_run(run_dir, test_df, n_datasets=-1,is_hpo=True)