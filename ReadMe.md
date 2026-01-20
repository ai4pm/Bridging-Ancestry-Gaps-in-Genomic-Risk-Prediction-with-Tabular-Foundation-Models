# ISMB 2026 – Genomics Instruction Tuning and Task Generation

This repository contains code and data pipelines for generating synthetic genotype–phenotype tasks, instruction-tuning tabular foundation models, and evaluating them on real-world Emerge III data.

Directory structure:

```
.
├── TaskGeneration
├── InstructionTuning
├── EmergeDataProcessing
└── ReadMe.md
```

---

## 1. Environment setup

We recommend using a clean Python virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

Install required packages:

```bash
pip install torch scikit-optimize matplotlib tabpfn==2.2.1
```

> Note: Install a CUDA-enabled version of PyTorch if you plan to run instruction tuning on GPUs. Refer to the official PyTorch installation instructions for your system.

---

## 2. Task generation pipeline

The synthetic task generation code lives under:

```
TaskGeneration/
```

### Entry point

The main entry point is:

```
TaskGeneration/make_data_df_ver2.py
```

In `main`, modify the following arguments when calling:

```
generate_clustered_gp_payloads_train_test
```

* `num_training`
* `num_testing`

These control the number of training and test tasks generated.

### Key difficulty-controlling parameters

In `main`, the following parameters govern task difficulty and structure:

#### `ls_multipliers`

Per-SNP lengthscales are defined as:

```
ℓ_j = multiplier * L_scale1
```

* Smaller multipliers → smaller ℓ_j
* Smaller ℓ_j → less correlation across ancestry → **harder tasks**

The pipeline logs:

```
stationarity_difficulty = mean(ℓ_j) / L_scale1 = mean(multipliers)
```

* Lower values → harder datasets

#### `cluster_sd_mult`

Controls cluster width as a fraction of `L_scale1`:

* Larger `cluster_sd_mult` → more within-cluster spread
* Leads to more overlap and heterogeneity
* Generally increases sample variability (effect on difficulty is model-dependent)

#### `num_clusters`

* More clusters → more multimodality in ancestry structure
* Can be harder for models that do not explicitly capture ancestry

#### Fixed choices

* GP amplitude is fixed to **1.0**
* This scales effect size variance but does **not** affect stationarity

---

## 3. Synthetic task data (Zenodo)

Pre-generated instruction-tuning tasks are hosted on Zenodo:

```
https://zenodo.org/api/files/592c3c33-11a8-4eb0-882e-28293d1f21b2
```

* Each task is stored in a separate file
* Separate manifests are provided for training and testing tasks

### Decompression

After downloading `InstructionTuneData.tar.xz`, extract with:

```bash
tar -xvf InstructionTuneData.tar.xz
```

---

## 4. Instruction tuning pipeline

Instruction tuning code is located under:

```
InstructionTuning/
```

### Entry point

The main entry point is:

```
RotatingDatasetTrainerHPO.py
```

### Running training

For single-GPU or multi-GPU training, use `torchrun`:

```bash
torchrun --nproc_per_node=NUM_GPUS rotating_trainer_hpo.py
```

* Set `NUM_GPUS=1` for single-GPU runs
* Increase for multi-GPU distributed training

### Hyperparameter search

Hyperparameters explored during instruction tuning are defined in `main` under:

```
search_space = ...
```

Modify this dictionary to adjust the hyperparameter ranges used during HPO.

---

## 5. Emerge III data processing and evaluation

Real-world evaluation code and data wrangling for Emerge III is located under:

```
EmergeDataProcessing/
```

* **Original Emerge III data is available via dbGaP**
* This directory contains preprocessing, formatting, and evaluation code used in downstream analyses

---

## Notes

* Synthetic tasks are designed to probe non-stationarity, ancestry structure, and sample-size limitations in genotype–phenotype prediction.
* The instruction-tuned models build on **TabPFN v2.2.1** and are intended as research prototypes rather than final models.

---

For questions or issues, please open a GitHub issue or contact the authors.# ISMB 2026 – Genomics Instruction Tuning and Task Generation

This repository contains code and data pipelines for generating synthetic genotype–phenotype tasks, instruction-tuning tabular foundation models, and evaluating them on real-world Emerge III data.

Directory structure:

```
.
├── TaskGeneration
├── InstructionTuning
├── EmergeDataProcessing
└── ReadMe.md
```

---

## 1. Environment setup

We recommend using a clean Python virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

Install required packages:

```bash
pip install torch scikit-optimize matplotlib tabpfn==2.2.1
```

> Note: Install a CUDA-enabled version of PyTorch if you plan to run instruction tuning on GPUs. Refer to the official PyTorch installation instructions for your system.

---

## 2. Task generation pipeline

The synthetic task generation code lives under:

```
TaskGeneration/
```

### Entry point

The main entry point is:

```
TaskGeneration/make_data_df_ver2.py
```

In `main`, modify the following arguments when calling:

```
generate_clustered_gp_payloads_train_test
```

* `num_training`
* `num_testing`

These control the number of training and test tasks generated.

### Key difficulty-controlling parameters

In `main`, the following parameters govern task difficulty and structure:

#### `ls_multipliers`

Per-SNP lengthscales are defined as:

```
ℓ_j = multiplier * L_scale1
```

* Smaller multipliers → smaller ℓ_j
* Smaller ℓ_j → less correlation across ancestry → **harder tasks**

The pipeline logs:

```
stationarity_difficulty = mean(ℓ_j) / L_scale1 = mean(multipliers)
```

* Lower values → harder datasets

#### `cluster_sd_mult`

Controls cluster width as a fraction of `L_scale1`:

* Larger `cluster_sd_mult` → more within-cluster spread
* Leads to more overlap and heterogeneity
* Generally increases sample variability (effect on difficulty is model-dependent)

#### `num_clusters`

* More clusters → more multimodality in ancestry structure
* Can be harder for models that do not explicitly capture ancestry

#### Fixed choices

* GP amplitude is fixed to **1.0**
* This scales effect size variance but does **not** affect stationarity

---

## 3. Synthetic task data (Zenodo)

Pre-generated instruction-tuning tasks are hosted on Zenodo:

```
https://zenodo.org/api/files/592c3c33-11a8-4eb0-882e-28293d1f21b2
```

* Each task is stored in a separate file
* Separate manifests are provided for training and testing tasks

### Decompression

After downloading `InstructionTuneData.tar.xz`, extract with:

```bash
tar -xvf InstructionTuneData.tar.xz
```

---

## 4. Instruction tuning pipeline

Instruction tuning code is located under:

```
InstructionTuning/
```

### Entry point

The main entry point is:

```
RotatingDatasetTrainerHPO.py
```

### Running training

For single-GPU or multi-GPU training, use `torchrun`:

```bash
torchrun --nproc_per_node=NUM_GPUS rotating_trainer_hpo.py
```

* Set `NUM_GPUS=1` for single-GPU runs
* Increase for multi-GPU distributed training

### Hyperparameter search

Hyperparameters explored during instruction tuning are defined in `main` under:

```
search_space = ...
```

Modify this dictionary to adjust the hyperparameter ranges used during HPO.

---

## 5. Emerge III data processing and evaluation

Real-world evaluation code and data wrangling for Emerge III is located under:

```
EmergeDataProcessing/
```

* **Original Emerge III data is available via dbGaP**
* This directory contains preprocessing, formatting, and evaluation code used in downstream analyses

---

## Notes

* Synthetic tasks are designed to probe non-stationarity, ancestry structure, and sample-size limitations in genotype–phenotype prediction.
* The instruction-tuned models build on **TabPFN v2.2.1** and are intended as research prototypes rather than final models.

---

For questions or issues, please open a GitHub issue or contact the authors.

## 6. All of Us data access and notebooks

To view the **All of Us** data wrangling pipeline and evaluation notebooks:

1. Obtain **Controlled Tier access** on the All of Us Researcher Workbench.
2. Once access is approved, email: dasanirb@researchallofus.org

## 7.  Access to ICL-NS-G2P-proto model
The final instruction-tuned version of **TabPFN** produced using the rotating dataset trainer is available in this repository at:

InstructionTuning/ModelsFromRotatingDatsetTrainer/
switch2_lr3e-05_wd0.02_epochs300__BEST/


This directory contains the best-performing checkpoint selected during instruction tuning.