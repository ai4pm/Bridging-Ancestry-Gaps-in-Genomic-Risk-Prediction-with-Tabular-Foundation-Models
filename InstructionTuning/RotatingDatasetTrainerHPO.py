import os
import re
import json
import time
import shutil
import random
import pickle
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
import copy
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from RotatingDatasetTrainer import (
    _deterministic_choice,
    _load_payload,
    _build_finetune_loader_for_dataset,
    _evaluate_on_test_frame_median,   # used indirectly by compute_point_ood_roc (if you keep that here)
    compute_point_id_roc,
    compute_point_ood_roc,
    checkpoint_at_switch,
    save_and_update_point_bests,
    save_and_update_rolling_bests,
    append_history_row,
    _middle_index_1based,              # optional: only if you call it directly
)


# === Import your utilities exactly as before ===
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


def _slugify_for_dir(d: Dict[str, Any]) -> str:
    """
    Build a compact directory-safe name like:
    switch8_lr1e-05_wd1e-02_epochs208
    """
    def fmt_val(v):
        if isinstance(v, float):
            # keep scientific for tiny/big, avoid spaces
            return f"{v:.0e}" if (v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e3)) else f"{v:.6f}".rstrip("0").rstrip(".")
        return str(v)
    parts = []
    if "num_epochs_before_switch" in d: parts.append(f"switch{d['num_epochs_before_switch']}")
    if "learning_rate" in d:            parts.append(f"lr{fmt_val(d['learning_rate'])}")
    if "weight_decay" in d:             parts.append(f"wd{fmt_val(d['weight_decay'])}")
    if "epochs" in d:                   parts.append(f"epochs{d['epochs']}")
    name = "_".join(parts)
    # sanitize
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)

class RotatingDatasetTrainer:
    """
    Wraps your former `main` block into a reusable, parameterized run.
    """
    def __init__(
        self,
        base_dir: str,
        main_run_dir: str,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        config: Dict[str, Any],
        classifier_config: Dict[str, Any],
        Roll_roc: int,
        ROLL_N: int,
        n_eval_datasets: int = -1,  # -1 => evaluate on all
    ):
        self.base_dir = base_dir
        self.main_run_dir = main_run_dir
        self.train_df = train_df
        self.test_df  = test_df
        self.config = config
        self.classifier_config = classifier_config
        self.Roll_roc = Roll_roc
        self.ROLL_N = ROLL_N
        self.n_eval_datasets = n_eval_datasets

        # DDP init
        self.local_rank = _setup_ddp()
        if self.local_rank is not None:
            self.config["device"] = f"cuda:{self.local_rank}"
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        assert "path_to_dataset" in self.train_df.columns, "train_df must have column 'path_to_dataset'"
        assert "path_to_dataset" in self.test_df.columns,  "test_df must have column 'path_to_dataset'"

        # seeds (global identical across ranks)
        self.global_seed = int(self.config.get("random_seed", 1994))
        random.seed(self.global_seed)
        np.random.seed(self.global_seed)
        torch.manual_seed(self.global_seed)
        os.environ["GLOBAL_SEED"] = str(self.global_seed)

    def run_one_experiment(self, hpo_overrides: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run one trial with overrides:
          - num_epochs_before_switch
          - finetuning.learning_rate
          - finetuning.weight_decay
        Returns a summary with paths + best scores needed for HPO selection.
        """
        # Apply overrides into copies (don’t mutate shared dicts)
        config = copy.deepcopy(self.config)
        classifier_config = copy.deepcopy(self.classifier_config)

        # apply HPO knobs
        if "num_epochs_before_switch" in hpo_overrides:
            num_epochs_before_switch = int(hpo_overrides["num_epochs_before_switch"])
        else:
            num_epochs_before_switch = 8  # default

        if "learning_rate" in hpo_overrides:
            config["finetuning"]["learning_rate"] = float(hpo_overrides["learning_rate"])

        if "weight_decay" in hpo_overrides:
            config["finetuning"]["weight_decay"] = float(hpo_overrides["weight_decay"])

        num_epochs_total         = int(config["finetuning"]["epochs"])
        num_epochs_before_save   = int(hpo_overrides.get("num_epochs_before_save", 2))
        n_eval_datasets          = self.n_eval_datasets

        # Run dir = main_run_dir / slug(hpo + key basics)
        slug_bits = {
            "num_epochs_before_switch": num_epochs_before_switch,
            "learning_rate": config["finetuning"]["learning_rate"],
            "weight_decay": config["finetuning"]["weight_decay"],
            "epochs": num_epochs_total,
        }
        trial_dir_name = _slugify_for_dir(slug_bits)
        run_dir = os.path.join(self.main_run_dir, trial_dir_name)
        Path(run_dir).mkdir(parents=True, exist_ok=True)

        # ---- Build classifier once (as before) ----
        classifier = TabPFNClassifier(**classifier_config, fit_mode="batched", differentiable_input=False)
        classifier._initialize_model_variables()

        if self.local_rank is not None:
            classifier.model_.to(self.local_rank)
            classifier.model_ = DDP(
                classifier.model_,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=False
            )

        # Optimizer (with wd split like before)
        wd = float(config["finetuning"].get("weight_decay", 1e-4))
        lr = float(config["finetuning"]["learning_rate"])
        decay, no_decay = [], []
        for n, p in classifier.model_.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim == 1 or n.endswith(".bias") else decay).append(p)
        optimizer = AdamW(
            [{"params": decay, "weight_decay": wd},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
        )
        loss_function = torch.nn.CrossEntropyLoss()

        base_train_seed = self.global_seed + (self.rank * 100_003)

        best_paths = {"point_ood": None, "point_id": None, "rolling_ood": None, "rolling_id": None}
        best_scores = {"point_ood": -float("inf"), "point_id": -float("inf"),
                       "rolling_ood": -float("inf"), "rolling_id": -float("inf")}
        history = []
        rolling_losses = []
        id_roc_queue  = deque(maxlen=self.Roll_roc)
        ood_roc_queue = deque(maxlen=self.Roll_roc)
        checkpoint_queue = deque()
        history_path = os.path.join(run_dir, "history.jsonl")

        # ===== initial dataset & loader =====
        switch_idx  = 0
        dataset_idx = _deterministic_choice(len(self.train_df), switch_idx, self.global_seed)
        cur_path    = self.train_df.iloc[dataset_idx]["path_to_dataset"]
        X_train, y_train, X_val, y_val, X_test, y_test = _load_payload(cur_path)

        # adapt batch size to your constraints
        config["finetuning"]["batch_size"] = int(
            min(config["n_inference_context_samples"], len(y_train), 1100) ##IMPORTANT HARD UPPER BOUND ON NUMBER OF INCONTEXT EXAMPLES YOU GET AT A TIME
        )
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

        # ===== main loop =====
        for epoch in range(num_epochs_total):
            # --- switch dataset ---
            if (epoch > 0) and (epoch % num_epochs_before_switch == 0):
                switch_idx += 1
                dataset_idx = _deterministic_choice(len(self.train_df), switch_idx, self.global_seed)
                cur_path = self.train_df.iloc[dataset_idx]["path_to_dataset"]

                X_train, y_train, X_val, y_val, X_test, y_test = _load_payload(cur_path)
                print(f'----- Switching rank {self.rank}, new training data shape {X_train.shape}, labels {y_train.shape}')

                # Recompute batch_size for the new dataset (may have fewer samples)
                config["finetuning"]["batch_size"] = int(
                    min(config["n_inference_context_samples"], len(y_train), 1100)
                )
                dataloader, _ds = _build_finetune_loader_for_dataset(
                    classifier,
                    X_train, y_train, X_val, y_val,
                    batch_size=config["finetuning"]["batch_size"],
                    meta_batch_size=config["finetuning"]["meta_batch_size"],
                    train_seed_per_rank=base_train_seed + 10_000 * switch_idx,
                )

                if dist.is_initialized():
                    dist.barrier(device_ids=[self.local_rank] if self.local_rank is not None else None)

                # --- switch-time eval + temp ckpt + best updates + history (rank 0) ---
                if _is_rank0():
                    point_id_roc, _cur_id_metrics = compute_point_id_roc(
                        classifier, X_train, y_train, X_test, y_test,
                        epoch_idx=epoch, eval_config=classifier_config
                    )
                    point_ood_roc, _cur_ood_eval = compute_point_ood_roc(
                        classifier, self.test_df, n_datasets=len(self.test_df) if n_eval_datasets == -1 else n_eval_datasets,
                        eval_config=classifier_config, global_seed=self.global_seed, rank=self.rank
                    )

                    # window housekeeping
                    if len(checkpoint_queue) >= self.Roll_roc:
                        old_epoch, old_path = checkpoint_queue.popleft()
                        try:
                            if os.path.exists(old_path):
                                os.remove(old_path)
                        except Exception as _e:
                            print(f"[cleanup] Could not remove evicted checkpoint {old_path}: {_e}")

                    tmp_ckpt_path = checkpoint_at_switch(classifier, run_dir, epoch, classifier_config)
                    checkpoint_queue.append((epoch, tmp_ckpt_path))

                    id_roc_queue.append(point_id_roc)
                    ood_roc_queue.append(point_ood_roc)

                    save_and_update_point_bests(
                        point_id_roc=point_id_roc,
                        point_ood_roc=point_ood_roc,
                        epoch=epoch,
                        tmp_ckpt_path=tmp_ckpt_path,
                        best_scores=best_scores,
                        best_paths=best_paths,
                        run_dir=run_dir,
                    )

                    rolling_id_roc, rolling_ood_roc = save_and_update_rolling_bests(
                        id_roc_queue=id_roc_queue,
                        ood_roc_queue=ood_roc_queue,
                        checkpoint_queue=checkpoint_queue,
                        Roll_roc=self.Roll_roc,
                        best_scores=best_scores,
                        best_paths=best_paths,
                        run_dir=run_dir,
                    )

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
                if len(rolling_losses) > self.ROLL_N:
                    rolling_losses.pop(0)
                progress_bar.set_postfix(loss=f"{loss.item():.4f}", ds=os.path.basename(cur_path))

        # final save (rank 0)
        final_path = None
        if _is_rank0():
            final_path = os.path.join(run_dir, f"model_final_e{num_epochs_total}.joblib")
            save_tabpfn(
                classifier,
                path=final_path,
                classifier_config=classifier_config,
                extra_meta={"epoch": num_epochs_total, "note": "final model at end of all epochs"},
                move_to_cpu_before_save=True,
            )

        # DDP finalize
        try:
            if dist.is_initialized():
                print(f"[rank {dist.get_rank()}] device={config['device']}, steps/epoch={len(dataloader)}")
                dist.barrier(device_ids=[self.local_rank] if self.local_rank is not None else None)
                if _is_rank0():
                    print("DDP training complete for trial:", trial_dir_name)
        except Exception:
            pass

        # Return trial summary (for HPO ranking)
        result = {
            "run_dir": run_dir,
            "trial_name": trial_dir_name,
            "best_scores": best_scores,
            "best_paths": best_paths,
            "final_model_path": final_path,
            "hpo_overrides": {
                "num_epochs_before_switch": num_epochs_before_switch,
                "learning_rate": config["finetuning"]["learning_rate"],
                "weight_decay": config["finetuning"]["weight_decay"],
            },
        }
        return result


class HyperparamTuner:
    """
    Simple HPO orchestrator:
      - Supports 'grid' or 'random' over provided search space.
      - Uses the RotatingDatasetTrainer to run each trial.
      - Selects best trial by: score = 2*best_rolling_ood + 1*best_rolling_id
      - Appends '__BEST' to the best run's directory name.
    """
    def __init__(
        self,
        trainer: RotatingDatasetTrainer,
        search_space: Dict[str, List[Any]],
        strategy: str = "grid",
        num_trials: Optional[int] = None,
        rng_seed: int = 2025,
    ):
        self.trainer = trainer
        self.search_space = search_space
        self.strategy = strategy
        self.num_trials = num_trials
        self.rng = np.random.default_rng(rng_seed)

    def _grid_points(self) -> List[Dict[str, Any]]:
        # keys: 'num_epochs_before_switch', 'learning_rate', 'weight_decay'
        keys = list(self.search_space.keys())
        lists = [self.search_space[k] for k in keys]
        pts = []
        def rec(idx, cur):
            if idx == len(keys):
                pts.append(dict(cur))
                return
            k = keys[idx]
            for v in lists[idx]:
                cur[k] = v
                rec(idx+1, cur)
        rec(0, {})
        return pts

    def _random_points(self, n: int) -> List[Dict[str, Any]]:
        # CHANGED: sample without replacement from the full grid; cap at total combos
        all_pts = self._grid_points()                  # all unique combinations
        if n >= len(all_pts):                          # if budget >= total combos, use all
            return all_pts
        idxs = self.rng.choice(len(all_pts), size=n, replace=False)
        return [all_pts[int(i)] for i in idxs]         # unique, no duplicates

    @staticmethod
    def _score_trial(best_scores: Dict[str, float]) -> float:
        # Your rule: 2 * rolling_ood + 1 * rolling_id
        r_ood = float(best_scores.get("rolling_ood", float("-inf")))
        r_id  = float(best_scores.get("rolling_id",  float("-inf")))
        return (2.0 * r_ood) + (1.0 * r_id)

    def run(self) -> Dict[str, Any]:
        if self.strategy not in ("grid", "random"):
            raise ValueError("strategy must be 'grid' or 'random'")

        if self.strategy == "grid":
            points = self._grid_points()
        else:
            if self.num_trials is None:
                raise ValueError("num_trials is required for random strategy")
            points = self._random_points(self.num_trials)

        results = []
        for i, hp in enumerate(points, 1):
            if _is_rank0():
                print(f"\n=== Trial {i}/{len(points)} | HPO params: {hp} ===")
            res = self.trainer.run_one_experiment(hp)
            results.append(res)

        # pick winner
        best_idx = None
        best_score = float("-inf")
        for i, res in enumerate(results):
            s = self._score_trial(res["best_scores"])
            if _is_rank0():
                print(f"[HPO] Trial {i+1} score={s:.6f}  -> dir={res['run_dir']}")
            if s > best_score:
                best_score = s
                best_idx = i

        winner = results[best_idx] if best_idx is not None else None
        if winner and _is_rank0():
            src = winner["run_dir"]
            dst = src + "__BEST"
            if not os.path.exists(dst):
                try:
                    os.rename(src, dst)
                    winner["run_dir"] = dst
                except Exception as e:
                    print(f"[HPO] Could not append __BEST to dir {src}: {e}")
        if dist.is_initialized():
            dist.barrier()
            if _is_rank0():
                print("HPO complete. Shutting down DDP.")
            dist.destroy_process_group()
        return {
            "results": results,
            "winner": winner,
            "best_score": best_score,
        }

# ------------------------------------------------------------------------------------
# ------------------------------- Example entry point --------------------------------
# ------------------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Example usage. Adjust paths/search space as needed.
    Run on single GPU:  python rotating_trainer_hpo.py
    Run on multi-GPU:   torchrun --nproc_per_node=NUM_GPUS rotating_trainer_hpo.py
    """
    base_dir = "."
    # where all trials go:
    main_run_dir = os.path.join(base_dir, f"ModelsFromRotatingDatsetTrainer")
    Path(main_run_dir).mkdir(parents=True, exist_ok=True)

    # Configs (same defaults as before; finetuning knobs will be overridden by HPO)
    config = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "random_seed": 1994,
        "n_inference_context_samples": 10000,
    }
    config["finetuning"] = {
        "epochs": 12,
        "learning_rate": 2e-5,     # default; overridden during HPO
        "weight_decay": 5e-2,      # default; overridden during HPO
        "meta_batch_size": 1,
    }

    classifier_config = {
        "ignore_pretraining_limits": True,
        "device": config["device"],
        "n_estimators": 8,
        "random_state": config["random_seed"],
        "inference_precision": torch.float32,
    }

    # Data manifests
    train_df = pd.read_csv("../TaskGeneration/InstructionTuneData/train_manifest.csv")
    test_df  = pd.read_csv("../TaskGeneration/InstructionTuneData/test_manifest.csv")
    print(f"There are {len(train_df)} training datasets and {len(test_df)} test datasets available.")

    # Rolling windows & loss smoothing
    Roll_roc = 2
    ROLL_N   = 2
    n_eval_datasets = -1  # evaluate all

    # Build trainer
    trainer = RotatingDatasetTrainer(
        base_dir=base_dir,
        main_run_dir=main_run_dir,
        train_df=train_df,
        test_df=test_df,
        config=config,
        classifier_config=classifier_config,
        Roll_roc=Roll_roc,
        ROLL_N=ROLL_N,
        n_eval_datasets=n_eval_datasets,
    )

    # every search-space entry must be a finite list of candidate values.
    search_space = {
        "num_epochs_before_switch": [2],
        "learning_rate": [3e-5,  4e-6],
        "weight_decay": [8e-2, 1e-1],
    }

    # Strategy can be "grid" (all combos) or "random" (sampled)
    tuner = HyperparamTuner(
        trainer=trainer,
        search_space=search_space,
        strategy="random",       # or "random"
        num_trials=14,       # required only for "random"
        rng_seed=2025,
    )
    hpo_summary = tuner.run()
    if _is_rank0():
        print("\n=== HPO Summary ===")
        print(json.dumps({
            "best_score": hpo_summary["best_score"],
            "winner": {
                "run_dir": hpo_summary["winner"]["run_dir"] if hpo_summary["winner"] else None,
                "trial_name": hpo_summary["winner"]["trial_name"] if hpo_summary["winner"] else None,
                "best_scores": hpo_summary["winner"]["best_scores"] if hpo_summary["winner"] else None,
                "hpo_overrides": hpo_summary["winner"]["hpo_overrides"] if hpo_summary["winner"] else None,
            }
        }, indent=2))