from functools import partial
import datetime
import os, time
import numpy as np
import sklearn.datasets
import torch
import random
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import Adam, Optimizer
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import copy
from typing import Tuple
from tabpfn.preprocessing import fit_preprocessing
from tabpfn import TabPFNClassifier
from tabpfn.finetune_utils import clone_model_for_evaluation
from tabpfn.utils import meta_dataset_collator
from typing import Dict, List, Tuple, Optional, Iterable
import gc, torch
import socket
import platform, joblib
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import pickle 

"""
export CUDA_VISIBLE_DEVICES=0,1
 torchrun --standalone --nproc_per_node=2 --master_port=29541 MultiGpuTraining.py
 torchrun --standalone --nproc_per_node=2 --master_port=29541 MultiGpuTraining.py > ../dasanirb_logs/log_$(date +"%Y%m%d_%H%M%S").txt 2>&1

A clean, deterministic multi-GPU training script for TabPFN that uses PyTorch DistributedDataParallel (DDP) to average gradients across GPUs while keeping the same number of optimizer steps per epoch as single-GPU training.
What it does
DDP setup (NCCL):
Initializes a process per GPU (torchrun --nproc_per_node=...), sets the local CUDA device, and wraps classifier.model_ in DistributedDataParallel.
Uses find_unused_parameters=True for safety with TabPFN’s conditional paths (can be turned off once the graph is stable).

Two-phase seeding for correctness & reproducibility:
Phase A (global, same on all ranks): builds dataset and splits deterministicallyfetch_covtype(..., random_state=global_seed), NumPy/Torch seeds set identically across ranks.
Phase B (per-rank): draws different in-context batches on each rank every step Rank-local seeds drive only the row sampling; the forward graph stays identical.

Frozen preprocessing to stabilize the graph: Creates ensemble configs and fits preprocessing once per process (same for every rank), then reuses them in every __getitem__. Prevents per-step changes to feature dims/active params, which avoids DDP deadlocks.

No DistributedSampler:The dataset resamples rows internally per call; both ranks iterate the full dataloader.
Result: same #steps/epoch as single GPU, but each step averages grads from two different per-rank batches.

Evaluation that works with DDP: evaluate_on_fixed_test unwraps DDP internally (copies the estimator, uses .module) before cloning for eval. Can run on all ranks for parity checks; only rank 0 saves.

Clean teardown (no hanging processes):
All ranks participate in dist.barrier() and dist.destroy_process_group() in a finally: block.
Closes tqdm and synchronizes CUDA before shutdown.

Why this matters
Deterministic data splits across ranks + per-rank sampling gives reproducible training while actually leveraging multiple GPUs. Frozen preprocessing stops the forward graph from changing step-to-step, avoiding subtle DDP reducer hangs.
Identical eval metrics on every rank prove the model weights are synchronized. Safe exit avoids leaked NCCL resources and lingering GPU processes.

"""

##Multi-GPU training with DDP
def _setup_ddp():
    lr = os.environ.get("LOCAL_RANK")
    if lr is None:
        return None
    local_rank = int(lr)
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return local_rank

def _is_rank0():
    return (not dist.is_initialized()) or dist.get_rank() == 0



class TabPFNBatchDataset(Dataset):
    def __init__(self, X_train, y_train, X_val, y_val, batch_size, classifier, seed: int = 1990, preprocessors: list  = None,
        ensemble_configs: list  = None,
        train_cat_ixs: list  = None,):
        """
        Custom Dataset for TabPFN finetuning with external train/val splits.

        Major changes:
          1) We create and fit ensemble configs + preprocessors ONCE (same on every rank)
             using a GLOBAL_SEED. This keeps the model's forward graph stable across steps/ranks.
          2) We keep a rank-local RNG (seed) and only resample row indices each __getitem__.
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.batch_size = batch_size
        self.train_size = len(X_train)
        self.val_size = len(X_val)
        self.val_batch_size = max(1, int(round(self.batch_size * self.val_size / self.train_size)))
        self.classifier = classifier
        self.n_ensembles = classifier.n_estimators
        self.cat_ix = getattr(classifier, "inferred_categorical_indices_", []) or []
        self.num_batches = max(1, len(X_train) // batch_size)

        # --- NEW (PHASE B): rank-local RNG so each rank draws different batches every step ---
        self.rng = np.random.default_rng(seed)
        if preprocessors is not None and ensemble_configs is not None:
            self.preprocessors = preprocessors
            self.ensemble_configs = ensemble_configs
            self.train_cat_ixs = train_cat_ixs or [ [] for _ in ensemble_configs ]
        else:
            # --- NEW (PHASE A): freeze ensemble configs & fitted preprocessors once, identical on all ranks ---
            # Expect you set os.environ["GLOBAL_SEED"] = str(global_seed) BEFORE constructing the dataset.
            global_seed = int(os.environ.get("GLOBAL_SEED", str(seed)))
            global_rng  = np.random.default_rng(global_seed)
            # (1) fixed configs per ensemble
            self.ensemble_configs, _, _ = self.classifier._initialize_dataset_preprocessing(
                self.X_train, self.y_train, global_rng
            )

            # (2) fixed, pre-fitted preprocessors per ensemble
            self.preprocessors = []
            self.train_cat_ixs = []
            for conf in self.ensemble_configs:
                itr = fit_preprocessing(
                    configs=[conf],
                    X_train=self.X_train,
                    y_train=self.y_train,
                    random_state=global_rng,   # <- fixed across ranks
                    cat_ix=self.cat_ix,
                    n_workers=1,
                    parallel_mode="block",
                )
                _, preprocessor, X_train_prep, y_train_prep, cat_ix = next(itr)
                self.preprocessors.append(preprocessor)
                self.train_cat_ixs.append(cat_ix)
        ###
        # inside TabPFNBatchDataset.__init__ after self.preprocessors is built
        # Xt0 = self.preprocessors[0].transform(self.X_val[:1]).X  # -> numpy array
        # print("preproc[0] output shape:", Xt0.shape, "| first 8 features:", Xt0[0, :8])##should eb same for all ranks 

    def __len__(self):
        return self.num_batches

    def __getitem__(self, idx):
        # Different random rows per rank/step (but same preprocessing/graph)
        train_idx = self.rng.choice(self.train_size, self.batch_size, replace=False)
        val_idx   = self.rng.choice(self.val_size,   self.val_batch_size, replace=False)

        X_train_batch = self.X_train[train_idx]
        y_train_batch = self.y_train[train_idx]
        X_val_batch   = self.X_val[val_idx]
        y_val_batch   = self.y_val[val_idx]

        X_trains, X_tests, y_trains, y_tests, cat_ixs, confs = [], [], [], [], [], []

        # Reuse frozen preprocessors/configs so feature dims and active params are stable
        for preproc, conf, cat_ix in zip(self.preprocessors, self.ensemble_configs, self.train_cat_ixs):
            X_train_prep = preproc.transform(X_train_batch).X
            X_val_prep   = preproc.transform(X_val_batch).X

            X_trains.append(torch.tensor(X_train_prep, dtype=torch.float32))
            X_tests.append(torch.tensor(X_val_prep,   dtype=torch.float32))
            y_trains.append(torch.tensor(y_train_batch, dtype=torch.long))
            y_tests.append(torch.tensor(y_val_batch,   dtype=torch.long))
            confs.append(conf)
            # If/when you need categoricals, switch to the canonical pair:
            # cat_ixs.append((cat_ix, []))

        # Keep your current placeholder shape unless you need real cat_ixs:
        cat_ixs = tuple([[] for _ in range(self.classifier.n_estimators)])
        return X_trains, X_tests, y_trains, y_tests, cat_ixs, confs




def evaluate_on_fixed_test(
    classifier: TabPFNClassifier,
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epoch_idx: int,
    eval_config
):
    """
    Clone the (finetuned) classifier into an evaluation-ready instance using
    clone_model_for_evaluation, then condition on the full train split and
    score the fixed test set — without touching the finetuning state.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    _src = classifier
    if hasattr(_src, "model_") and hasattr(_src.model_, "module"):
        _src = copy.deepcopy(_src)
        _src.model_ = _src.model_.module  # unwrap
    # Build eval clone in standard prediction mode (no batched-mode warning, no re-init of your finetuned state)
    eval_classifier = clone_model_for_evaluation(
        _src, eval_config, TabPFNClassifier
    )

    with torch.no_grad():
        eval_classifier.fit(X_train_full, y_train_full)
        probabilities = eval_classifier.predict_proba(X_test)

    # Metrics (keep your old prints + add ROC/LogLoss like your evaluate_model snippet)
    y_pred = np.argmax(probabilities, axis=1)
    acc   = accuracy_score(y_test, y_pred)
    f1m   = f1_score(y_test, y_pred, average="macro")
    try:
        n_classes = probabilities.shape[1]
        if n_classes == 2:
            y_true = np.asarray(y_test)
            roc = roc_auc_score(y_true, probabilities[:, 1])
        else:
            roc  = roc_auc_score(y_test, probabilities, multi_class="ovr", average="weighted")
        ll   = log_loss(y_test, probabilities)
    except Exception as e:
        print(f"An error occurred during ROC/LogLoss computation: {e}")
        roc, ll = np.nan, np.nan

    print(f"================[Eval @ epoch {epoch_idx+1:02d}] rank {rank} "
          f"Test Acc: {acc:.4f} | Macro-F1: {f1m:.4f} | ROC-AUC(w): {roc:.4f} | LogLoss: {ll:.4f}")

    return {"acc": acc, "f1_macro": f1m, "roc_auc_weighted": roc, "logloss": ll}



def fetch_balanced_covtype_3class(n_per_class, num_classes, random_seed=42):
    X_all, y_all = sklearn.datasets.fetch_covtype(return_X_y=True, shuffle=True, random_state=random_seed)
    rng = np.random.default_rng(random_seed)
    classes = np.unique(y_all)
    selected_classes = classes[:num_classes]  # pick first 3 classes

    idxs = []
    for c in selected_classes:
        class_idxs = np.where(y_all == c)[0]
        chosen = rng.choice(class_idxs, size=n_per_class, replace=False)
        idxs.append(chosen)
    idxs = np.concatenate(idxs)
    rng.shuffle(idxs)

    X_bal = X_all[idxs]
    y_bal = y_all[idxs]
    unique_classes = np.unique(y_bal)
    class_map = {c: i for i, c in enumerate(unique_classes)}
    y_bal = np.vectorize(class_map.get)(y_bal)
    return X_bal, y_bal

def _get_core_module(m):
    """
    Return the raw nn.Module with parameters (unwrapped if inside DDP).
    Works for TabPFNClassifier instances (m.model_).
    """
    core = m.model_
    # unwrap if DDP
    if hasattr(core, "module"):
        core = core.module
    return core

def save_tabpfn(
    model,
    path: str = "best_tabpfn.joblib",
    *,
    classifier_config: Optional[dict] = None,
    extra_meta: Optional[dict] = None,
    move_to_cpu_before_save: bool = True,
):
    """
    TODO: This does not save optimizer or scheduler states - only model snapshot develop a saver and loader that does that if needed
    Strict DDP-safe snapshot:

    1) Unwrap live model's core module (no DDP wrappers).
    2) Build a *fresh* TabPFNClassifier from `classifier_config`.
    3) Initialize its variables so the architecture is created.
    4) Load the state_dict() from the live core into the fresh core.
    5) Move snapshot to CPU, attach finetune preprocessors if present.
    6) Save only this *clean* CPU snapshot + meta via joblib.
    """
    if classifier_config is None:
        raise ValueError("save_tabpfn requires classifier_config with the model hyperparams.")

    # 1) unwrap core (no DDP)
    live_core = _get_core_module(model)

    # 2) build a fresh classifier object (clean; never DDP-wrapped)
    clean = TabPFNClassifier(**{**classifier_config, "device": "cpu"}, fit_mode="batched", differentiable_input=False)
    # 3) make sure its submodules exist
    clean._initialize_model_variables()  # sets clean.model_

    # 4) copy weights (state_dict) from live to clean
    with torch.no_grad():
        # move a copy of the live state_dict to CPU (map_location avoids GPU requirement)
        sd = {k: v.detach().cpu() for k, v in live_core.state_dict().items()}
        _ = clean.model_.state_dict()  # ensure created
        clean.model_.load_state_dict(sd, strict=True)

    # 5) move clean to CPU & copy finetune-related attrs that are needed for inference
    if move_to_cpu_before_save:
        try:
            clean.model_.to("cpu")
            clean.device = torch.device("cpu")
        except Exception:
            pass

    # If your inference path uses any of these, copy them:
    for attr in ["_finetune_preprocessors", "_finetune_ensemble_configs", "_finetune_train_cat_ixs"]:
        if hasattr(model, attr):
            setattr(clean, attr, getattr(model, attr))

    # sanity: ensure no DDP wrapper in the object we're saving
    if hasattr(clean.model_, "module"):
        # should never happen with the rebuild route
        clean.model_ = clean.model_.module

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
    print(f"✅ Saved TabPFN model to {path} (DDP-safe, CPU snapshot)")


def load_tabpfn(path: str):
    """
    Load a saved TabPFN estimator and move its torch module to the requested device.
    """
    payload = joblib.load(path)
    model = payload["model"]
    meta  = payload.get("meta", {})
    device =  meta["classifier_config"]['device']
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        model.model_.to(device)
        model.device = torch.device(device)
    except Exception as e:
        print(f"⚠️ Could not move model to {device}: {e}")

    return model, meta


if __name__ == "__main__":
    try:
        ##training and data configs
        config = {
            # Sets the computation device ('cuda' for GPU if available, otherwise 'cpu').
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            # The total number of samples to draw from the full dataset. This is useful for
            # managing memory and computation time, especially with large datasets.
            # For very large datasets the entire dataset is preprocessed and then
            # fit in memory, potentially leading to OOM errors.
            "num_samples_to_use": 1000,
            # A seed for random number generators to ensure that data shuffling, splitting,
            # and model initializations are reproducible.
            "random_seed": 1994,
            # The proportion of the dataset to allocate to the valid set for final evaluation.
            "valid_set_ratio": 0.3,
            # During evaluation, this is the number of samples from the training set given to the
            # model as context before it makes predictions on the test set.
            "n_inference_context_samples": 10000,
        }
        config["finetuning"] = {
            # The total number of passes through the entire fine-tuning dataset.
            "epochs": 3,
            # A small learning rate is crucial for fine-tuning to avoid catastrophic forgetting.
            "learning_rate": 1e-5,
            # Meta Batch size for finetuning, i.e. how many datasets per batch. Must be 1 currently.
            "meta_batch_size": 1,
            # The number of samples within each training data split. It's capped by
            # n_inference_context_samples to align with the evaluation setup.
            "batch_size": int(
                min(
                    config["n_inference_context_samples"],
                    config["num_samples_to_use"] * (1 - config["valid_set_ratio"]), 300 #dasanirb just added something to control the batchs ize 
                )
            ),
        }
        base_dir = "/nfs/home/adas23/projects/TabPFN/dasanirb_saved_models"
        local_rank = _setup_ddp()
        if local_rank is not None:
            config["device"] = f"cuda:{local_rank}" 
        rank = dist.get_rank() if dist.is_initialized() else 0
        # ========================= [PHASE A] GLOBAL SEED =========================
        # Same seed on ALL ranks to make data building (download/shuffle/splits) identical.
        global_seed = int(config["random_seed"])
        random.seed(global_seed)
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)
        os.environ["GLOBAL_SEED"] = str(global_seed)
        num_classes = 3
        X_all, y_all = fetch_balanced_covtype_3class(n_per_class=int((config["num_samples_to_use"]+300)/num_classes), num_classes=num_classes, random_seed=global_seed)
        rng = np.random.default_rng(config["random_seed"])
        num_samples_to_use = min(config["num_samples_to_use"], len(y_all))
        indices = rng.choice(np.arange(len(y_all)), size=num_samples_to_use, replace=False)
        X, y = X_all[indices], y_all[indices]
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=config["valid_set_ratio"], random_state=config["random_seed"], stratify=y
        )
        print(f"First value in x_train is {X_train[0]}, and y_train is {y_train[0]} for rank {local_rank}, should be same across rankls as we use global seed")
        mask_unused = np.ones(len(y_all), dtype=bool)
        mask_unused[indices] = False               # everything *not* used for train/val is reserved for testing
        X_test = X_all[mask_unused]
        y_test = y_all[mask_unused]
        payload = {
        "train": [X_train, y_train],
        "gradient_signal": [X_val, y_val],
        "HPO": [None, None],
        "holdout": [X_test, y_test],
        }
        data_fname = str(base_dir) + f"/save_data/MGPU_data_9_24_2025.pkl"
        with open(data_fname, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        ##====================== Model training and finetuning ======================##
        classifier_config = {
        "ignore_pretraining_limits": True,
        "device": config["device"],
        "n_estimators": 2,  # Set your ensemble size here
        "random_state": config["random_seed"],
        "inference_precision": torch.float32,
        }
        classifier = TabPFNClassifier(
            **classifier_config, fit_mode="batched", differentiable_input=False
        )
        classifier._initialize_model_variables()
        if local_rank is not None:
            classifier.model_.to(local_rank)
            classifier.model_ = DDP(
                classifier.model_,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False
            )
        optimizer = Adam(
            classifier.model_.parameters(), lr=config["finetuning"]["learning_rate"]
        )

        # ====================== [PHASE B] PER-RANK TRAIN SEED ======================
        # Different seed PER rank (after data is fixed) so each rank samples different batches per step.
        train_seed = global_seed + rank * 100_003  # big stride to avoid overlap
        random.seed(train_seed)
        np.random.seed(train_seed)
        torch.manual_seed(train_seed)
        torch.cuda.manual_seed_all(train_seed)
        print(f"Rank {rank} using train_seed {train_seed} for batch sampling.")
        # Custom dataset and dataloader
        custom_dataset = TabPFNBatchDataset(
            X_train, y_train, X_val, y_val, config["finetuning"]["batch_size"], classifier,
            seed=train_seed,   # <-- key: per-rank RNG inside the dataset
        )

        # print(f''' ===================== Exploring the custom_dataset returned by TabPFNBatchDataset =====================''')
        # print("Type of training_datasets:", type(custom_dataset))
        # print("Attributes of training_datasets:", dir(custom_dataset))

        # # Print what __getitem__ returns for a sample index
        # sample = custom_dataset[0]
        # for i, item in enumerate(sample):
        #     if isinstance(item, list):
        #         print(f"  Item {i} (for rank {rank}): type=list, length={len(item)}")
        #         if item:
        #             print(f"    First element type : {type(item[0])}")
        #             if all(isinstance(x, torch.Tensor) for x in item):
        #                 for j, tensor in enumerate(item):
        #                     print(f"      Tensor {j} shape: {tensor.shape} , first element: {tensor.flatten()[0]} for rank {rank}")
        #     else:
        #         print(f"  Item {i}: type={type(item)}, value={item}")

        dataloader = DataLoader(
            custom_dataset,
            batch_size=config["finetuning"]["meta_batch_size"],
            collate_fn=meta_dataset_collator,
        )
        classifier._finetune_preprocessors     = getattr(custom_dataset, "preprocessors", None)
        classifier._finetune_ensemble_configs  = getattr(custom_dataset, "ensemble_configs", None)
        classifier._finetune_train_cat_ixs     = getattr(custom_dataset, "train_cat_ixs", None)
        loss_function = torch.nn.CrossEntropyLoss()
        ### checking if modle is being reinitialized at every step 
        # --- Finetuning Loop ---
        for epoch in range(config["finetuning"]["epochs"]):
            progress_bar = tqdm(dataloader, desc=f"Finetuning Epoch {epoch+1}")
            for (
                X_train_batch,
                X_test_batch,
                y_train_batch,
                y_test_batch,
                cat_ixs,
                confs,
            ) in progress_bar:
                if isinstance(confs, list) and len(confs) == 1 and isinstance(confs[0], list):
                    confs = confs[0]
                optimizer.zero_grad()
                classifier.fit_from_preprocessed(
                    X_train_batch, y_train_batch, cat_ixs, confs
                )
                predictions = classifier.forward(X_test_batch, return_logits=True)
                # print(f''' shape of predictions is {predictions.shape}, and y_test_batch is {y_test_batch[0].shape}''')
                loss = loss_function(predictions, y_test_batch[0].to(config["device"]))
                loss.backward()
                optimizer.step()
                progress_bar.set_postfix(loss=f"{loss.item():.4f} from rank {rank}")
                
            if ((epoch) % 2 == 0) & (rank == 0):
                _metrics = evaluate_on_fixed_test(
                    classifier=classifier,
                    X_train_full=X_train,  # use your whole training split to condition predictions
                    y_train_full=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    epoch_idx=epoch,
                    eval_config=classifier_config
                )

        print("--- ✅ Finetuning Finished ---")
        _metrics = evaluate_on_fixed_test(
                classifier=classifier,
                X_train_full=X_train,  # use your whole training split to condition predictions
                y_train_full=y_train,
                X_test=X_test,
                y_test=y_test,
                epoch_idx=epoch,
                eval_config=classifier_config
            )

        # save right after finetuning + your final eval
        if _is_rank0():
            save_path = os.path.join(base_dir, f"MGPU_model_9_24_2025.joblib")
            save_tabpfn(
                classifier,
                path=save_path,
                classifier_config=classifier_config,
                extra_meta={"final_metrics": _metrics},
                move_to_cpu_before_save=True,   # good default; loader moves it back
            )
            print("Saved to:", save_path)
    finally:
        if dist.is_initialized():
            print(f"[rank {dist.get_rank()}] device={config['device']}, steps/epoch={len(dataloader)}")
            dist.barrier()
            if _is_rank0():
                print("DDP training complete.")
            dist.destroy_process_group() 