# End-to-End GWAS → LD-Pruned Dosage → ML Dataset Pipeline

This document describes the complete end-to-end pipeline implemented by  
`run_condition_pipeline.sh`.

The pipeline starts from dbGaP eMERGE III **imputed genotype VCFs** and **phenotype tables**, performs **GWAS on a training set**, applies **statistical filtering and LD pruning**, and produces **machine-learning-ready tabular datasets** (train + test) with aligned SNP features across chromosomes.

---

## 1. What This Pipeline Does (High-Level)

For a given **condition** (e.g. `t2d`):

1. Builds **shared phenotype, covariate, and train/test split files** once
2. For each chromosome:
   - Extracts chromosome-specific VCF
   - Converts VCF → PLINK PGEN
   - Runs **GWAS on TRAIN samples only**
   - Filters GWAS results to candidate SNPs
   - Ensures unique variant IDs
   - Performs LD pruning (TRAIN only)
   - Exports **dosage matrices** for TRAIN and TEST
   - Assembles **tabular ML datasets** (dosage + covariates + label)
3. Combines per-chromosome datasets into **final train/test tables**
4. Produces a **SNP metadata table** describing all retained variants

All steps are reproducible, logged, and organized by chromosome.

---

## 2. What You Need Before Running

### 2.1 Software
- `plink2` (v2.x)
- Python ≥ 3.9 with:
  - `pandas`
  - `numpy`

### 2.2 Required Input Files (Already Downloaded)

Your `--data-dir` must contain:

phg001416.v1.NHGRI_eMERGE_III_HRC_Imputed_v2.genotype-calls-vcf.c1.GRU.tar
phs001584.v2.pht010214.v1.p2.c1.eMERGE_III_HRC_Phecode.GRU.txt.gz
phs001584.v2.pht010215.v1.p2.c1.eMERGE_III_HRC_Demographics.GRU.txt.gz
phs001584.v2.pht009072.v2.p2.c1.eMERGE_III_HRC_CaseControl.GRU.txt.gz
phs001584.v2.pht009071.v2.p2.c1.eMERGE_III_HRC_BMI.GRU.txt.gz
phg001416.v1_FINAL/phg001416.v1_release_manifest.txt

yaml
Copy code

### 2.3 Condition Coding
The condition must already exist in the CaseControl table, e.g.:

| Condition | Column Used            | Meaning |
|---------|------------------------|---------|
| t2d     | CASE_CONTROL_T2D       | T2D case/control |

The pipeline expects:
- case → PLINK code `2`
- control → PLINK code `1`
- unknown → excluded

---

## 3. How to Run the Pipeline

### Command
```bash
bash run_condition_pipeline.sh \
  --data-dir /path/to/EmergeTry3 \
  --out-dir  /path/to/output_root \
  --condition t2d \
  --percent-test 10 \
  --chr chr22
Arguments
Argument	Meaning
--data-dir	Directory with dbGaP phenotype + genotype tar
--out-dir	Root output directory
--condition	Condition name (e.g. t2d)
--percent-test	Percent of subjects held out for test
--chr	chr22 or all

4. Output Directory Layout
After running, the pipeline creates:

csharp
Copy code
<out-dir>/
└── t2d_all_YYYYMMDD-HHMMSS/
    ├── shared/
    │   ├── train.keep
    │   ├── test.keep
    │   ├── pheno.txt
    │   ├── covar.txt
    │   ├── demo_extra.txt
    │   └── split_summary.txt
    │
    ├── chr22/
    │   ├── logs/
    │   ├── step_vcf/
    │   ├── step_pgen/
    │   ├── step_gwas/
    │   ├── step_filter/
    │   ├── step_uids/
    │   ├── step_ld/
    │   └── step_dosage/
    │
    └── combined/
        ├── t2d_tabular_train.tsv
        ├── t2d_tabular_test.tsv
        └── t2d_snp_info.tsv
Each chromosome is fully self-contained and reproducible.

5. Shared Files (Created Once)
5.1 train.keep / test.keep
PLINK keep files:

nginx
Copy code
FID IID
0   27100000
Same split used for all chromosomes

Ensures no data leakage

5.2 pheno.txt
PLINK phenotype file:

nginx
Copy code
FID IID t2d_PLINK
0   27100000 2
5.3 covar.txt
Covariates used in GWAS:

nginx
Copy code
FID IID SEX_NUM BMI_OBSERVATION_AGE BODY_MASS_INDEX
5.4 demo_extra.txt
Retained for ML only:

YEAR_BIRTH

RACE

ETHNICITY

6. Per-Chromosome Steps (1–6)
Step 1 — VCF Extraction
Input

Large genotype tar

Chromosome name

Command

bash
Copy code
tar -xvf ...GRU.tar chr22.dose.emerge_ids.consented.merged_c1.vcf.gz
Output

bash
Copy code
step_vcf/chr22.dose.emerge_ids.consented.merged_c1.vcf.gz
Step 2 — VCF → PGEN (All Samples)
Input

Chromosome VCF

Output

Copy code
step_pgen/
  chr22_t2d.pgen
  chr22_t2d.pvar.zst
  chr22_t2d.psam
Contains all samples, enabling reuse for:

GWAS

LD pruning

dosage export

Step 3 — GWAS (TRAIN Only)
Input

PGEN

train.keep

phenotype + covariates

Command

bash
Copy code
plink2 --pfile ... --keep train.keep --glm
Output

bash
Copy code
step_gwas/chr22_t2d_gwas.t2d_PLINK.glm.logistic.hybrid
Each row = one SNP association test.

Step 4 — GWAS Filtering
Input

GWAS results

Filtering

TEST == ADD

MAF ≥ 0.01

P < 1e-4

Valid statistics

Output

Copy code
step_filter/
  chr22_t2d_gwas_filtered.tsv
  chr22_t2d_candidates.snplist
  chr22_t2d_top100.tsv
Step 5 — LD Pruning (TRAIN Only)
5A — Unique Variant IDs
Ensures stable IDs:

perl
Copy code
chr:pos:ref:alt
Output

bash
Copy code
step_uids/chr22_t2d_uids.{pgen,pvar.zst,psam}
5B — Candidate UID snplist
Copy code
chr22_t2d_candidates.uids.snplist
5C — LD pruning
bash
Copy code
plink2 --indep-pairwise 250kb 1 0.1
Output

csharp
Copy code
step_ld/
  chr22_t2d_ld.prune.in
  chr22_t2d_ld.prune.out
Step 6 — Dosage Export & Tabular Assembly
6A — Dosage Export
Using same SNPs, two exports:

Copy code
step_dosage/
  chr22_t2d_train.raw
  chr22_t2d_test.raw
6B — Assemble ML Tables
Each per-chromosome table contains:

SNP dosages

Covariates:

SEX_NUM

BMI_OBSERVATION_AGE

BODY_MASS_INDEX

YEAR_BIRTH

RACE

ETHNICITY

Label: t2d_LABEL (0/1)

Outputs

Copy code
chr22_t2d_tabular_train.tsv
chr22_t2d_tabular_test.tsv
chr22_t2d_snp_info.tsv