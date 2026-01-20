#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run_condition_pipeline.sh \
#     --data-dir /path/to/EmergeTry3 \
#     --out-dir  /path/to/out \
#     --condition t2d \
#     --percent-test 20 \
#     --chr chr22
#
#   --chr all  => runs chr1..chr22

# -----------------------
# Args
# -----------------------
DATA_DIR=""
OUT_DIR=""
COND=""
PCT_TEST=""
CHR_OPT="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --condition) COND="$2"; shift 2 ;;
    --percent-test) PCT_TEST="$2"; shift 2 ;;
    --chr) CHR_OPT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ -z "${DATA_DIR}" || -z "${OUT_DIR}" || -z "${COND}" || -z "${PCT_TEST}" ]]; then
  echo "Missing required args."
  exit 1
fi

TS="$(date +%Y%m%d-%H%M%S)"
RUN_ROOT="${OUT_DIR}/${COND}_all_${TS}"
mkdir -p "${RUN_ROOT}"

# -----------------------
# Tools / Inputs
# -----------------------
PLINK="/lustre/isaac24/scratch/adas23/dbGapData/Emerge/software/plink2"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PIPE_DIR="${SCRIPT_DIR}"

TAR_VCF="${DATA_DIR}/phg001416.v1.NHGRI_eMERGE_III_HRC_Imputed_v2.genotype-calls-vcf.c1.GRU.tar"



# -----------------------
# Step A: Prepare shared phenotype/covariate + train/test split (one time)
# -----------------------
SHARED="${RUN_ROOT}/shared"
mkdir -p "${SHARED}"

python "${PIPE_DIR}/01_prepare_shared_tables.py" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${SHARED}" \
  --condition "${COND}" \
  --percent-test "${PCT_TEST}"

# These are produced:
#   ${SHARED}/train.keep
#   ${SHARED}/test.keep
#   ${SHARED}/pheno.txt
#   ${SHARED}/covar.txt
#   ${SHARED}/demo_extra.txt

# -----------------------
# Choose chromosomes
# -----------------------
CHRS=()
if [[ "${CHR_OPT}" == "all" ]]; then
  for i in $(seq 1 22); do CHRS+=("chr${i}"); done
else
  CHRS+=("${CHR_OPT}")
fi

# -----------------------
# Per-chrom pipeline
# -----------------------
for CHR in "${CHRS[@]}"; do
  CHR_DIR="${RUN_ROOT}/${CHR}"
  mkdir -p "${CHR_DIR}"/{logs,step_vcf,step_pgen,step_gwas,step_filter,step_uids,step_ld,step_dosage}

  LOG="${CHR_DIR}/logs/${CHR}_${COND}_${TS}.log"
  echo "[INFO] Processing ${CHR} -> ${CHR_DIR}" | tee -a "${LOG}"

VCF_MEMBER="./phg001416.v1.NHGRI_eMERGE_III_HRC_Imputed_v2.genotype-calls-vcf.c1/${CHR}.dose.emerge_ids.consented.merged_c1.vcf.gz"
VCF_OUT="${CHR_DIR}/step_vcf/${CHR}.dose.emerge_ids.consented.merged_c1.vcf.gz"

# 1) Extract VCF for this chromosome if not present
if [[ ! -f "${VCF_OUT}" ]]; then
  echo "[STEP] Extract VCF ${CHR}" | tee -a "${LOG}"
  ( cd "${CHR_DIR}/step_vcf" && \
    tar -xvf "${TAR_VCF}" --strip-components=2 "${VCF_MEMBER}" \
  ) >> "${LOG}" 2>&1
fi

  # 2) VCF -> PGEN for all subjects (saves time; GWAS only on train)
  echo "[STEP] VCF -> PGEN " | tee -a "${LOG}"
  "${PLINK}" \
    --vcf "${VCF_OUT}" dosage=DS \
    --make-pgen vzs \
    --threads 6 \
    --memory 35000 \
    --out "${CHR_DIR}/step_pgen/${CHR}_${COND}" \
    >> "${LOG}" 2>&1

  # 3) GWAS (train only)
  echo "[STEP] GWAS (train only)" | tee -a "${LOG}"
  "${PLINK}" \
    --pfile "${CHR_DIR}/step_pgen/${CHR}_${COND}" vzs \
    --keep "${SHARED}/train.keep" \
    --pheno "${SHARED}/pheno.txt" \
    --pheno-name "${COND}_PLINK" \
    --covar "${SHARED}/covar.txt" \
    --covar-name SEX_NUM,BMI_OBSERVATION_AGE,BODY_MASS_INDEX \
    --covar-variance-standardize \
    --glm hide-covar \
    --threads 6 \
    --memory 35000 \
    --out "${CHR_DIR}/step_gwas/${CHR}_${COND}_gwas" \
    >> "${LOG}" 2>&1

  # 4) Filter GWAS -> candidate snplist
  echo "[STEP] Filter GWAS -> candidates" | tee -a "${LOG}"
  python "${PIPE_DIR}/02_filter_gwas.py" \
    --gwas "${CHR_DIR}/step_gwas/${CHR}_${COND}_gwas.${COND}_PLINK.glm.logistic.hybrid" \
    --out-dir "${CHR_DIR}/step_filter" \
    --chr "${CHR}" \
    --condition "${COND}" \
    --p-thresh 1e-4 \
    --maf-min 0.01 \
    >> "${LOG}" 2>&1

  # 5) Make unique IDs PGEN (uids) for LD prune + dosage export
  echo "[STEP] Unique IDs PGEN" | tee -a "${LOG}"
  "${PLINK}" \
    --pfile "${CHR_DIR}/step_pgen/${CHR}_${COND}" vzs \
    --set-all-var-ids @:#:\$r:\$a \
    --rm-dup force-first \
    --make-pgen vzs \
    --threads 6 \
    --memory 35000 \
    --out "${CHR_DIR}/step_uids/${CHR}_${COND}_uids" \
    >> "${LOG}" 2>&1

  # 5b) Rewrite candidate snplist to match uids
  echo "[STEP] Candidate snplist -> uids snplist" | tee -a "${LOG}"
  python "${PIPE_DIR}/03_make_uids_snplist.py" \
    --filtered "${CHR_DIR}/step_filter/${CHR}_${COND}_gwas_filtered.tsv" \
    --out-snplist "${CHR_DIR}/step_uids/${CHR}_${COND}_candidates.uids.snplist" \
    >> "${LOG}" 2>&1

  # 5c) LD prune (train only)
  echo "[STEP] LD prune (train only)" | tee -a "${LOG}"
  "${PLINK}" \
    --pfile "${CHR_DIR}/step_uids/${CHR}_${COND}_uids" vzs \
    --keep "${SHARED}/train.keep" \
    --extract "${CHR_DIR}/step_uids/${CHR}_${COND}_candidates.uids.snplist" \
    --indep-pairwise 250 kb 1 0.1 \
    --out "${CHR_DIR}/step_ld/${CHR}_${COND}_ld" \
    --threads 6 \
    --memory 35000 \
    >> "${LOG}" 2>&1

  # 6) Export dosage for TRAIN and TEST (same pruned SNPs)
  echo "[STEP] Export dosage train/test" | tee -a "${LOG}"
  "${PLINK}" \
    --pfile "${CHR_DIR}/step_uids/${CHR}_${COND}_uids" vzs \
    --extract "${CHR_DIR}/step_ld/${CHR}_${COND}_ld.prune.in" \
    --keep "${SHARED}/train.keep" \
    --export A \
    --out "${CHR_DIR}/step_dosage/${CHR}_${COND}_train" \
    --threads 6 \
    --memory 35000 \
    >> "${LOG}" 2>&1

  "${PLINK}" \
    --pfile "${CHR_DIR}/step_uids/${CHR}_${COND}_uids" vzs \
    --extract "${CHR_DIR}/step_ld/${CHR}_${COND}_ld.prune.in" \
    --keep "${SHARED}/test.keep" \
    --export A \
    --out "${CHR_DIR}/step_dosage/${CHR}_${COND}_test" \
    --threads 6 \
    --memory 35000 \
    >> "${LOG}" 2>&1

  # 6b) Assemble per-chrom tabular train/test + snp info table (per chr)
  echo "[STEP] Assemble per-chrom tabular train/test + snpinfo" | tee -a "${LOG}"
  python "${PIPE_DIR}/04_assemble_tabular.py" \
    --dosage-train "${CHR_DIR}/step_dosage/${CHR}_${COND}_train.raw" \
    --dosage-test  "${CHR_DIR}/step_dosage/${CHR}_${COND}_test.raw" \
    --covar "${SHARED}/covar.txt" \
    --demo-extra "${SHARED}/demo_extra.txt" \
    --pheno "${SHARED}/pheno.txt" \
    --condition "${COND}" \
    --chr "${CHR}" \
    --prune-in "${CHR_DIR}/step_ld/${CHR}_${COND}_ld.prune.in" \
    --gwas-filtered "${CHR_DIR}/step_filter/${CHR}_${COND}_gwas_filtered.tsv" \
    --out-dir "${CHR_DIR}/step_dosage" \
    >> "${LOG}" 2>&1

done

# -----------------------
# Combine across chromosomes
# -----------------------
COMB="${RUN_ROOT}/combined"
mkdir -p "${COMB}"

python "${PIPE_DIR}/05_combine_chrom_tables.py" \
  --run-root "${RUN_ROOT}" \
  --condition "${COND}" \
  --out-dir "${COMB}"

echo "[DONE] Outputs in: ${RUN_ROOT}"
