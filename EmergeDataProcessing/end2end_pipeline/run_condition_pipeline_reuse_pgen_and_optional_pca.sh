#!/usr/bin/env bash
#
# run_condition_pipeline_reuse_pgen_and_optional_pca.sh
#
# PURPOSE
# -------
# Run the same pipeline as run_condition_pipeline.sh:
#   01_prepare_shared_tables.py
#   per-chr: GWAS -> filter -> UIDs -> LD prune -> dosage export -> assemble
#   combine across chromosomes (05_combine_chrom_tables.py)
#
# BUT it REUSES already-generated per-chr PGENs (typically chr*_all.*) from a
# previous run and therefore SKIPS:
#   - extracting per-chr VCFs from the tar
#   - converting VCF -> PGEN
#
# SAFETY CHECK
# ------------
# After train/test splits are created, we verify that all samples in train.keep
# and test.keep exist in the reused PGEN's *.psam. If missing, we exit and
# report how many are absent.
#
# OPTIONAL PCA MERGE
# ------------------
# If --add-pca-coords is set, merges PCs (PC1..PC{npc}) from:
#   --pgen-run-root/pca/pca{npc}_with_race_ethnicity.tsv
# into the combined outputs:
#   combined/{cond}_tabular_data_train.tsv
#   combined/{cond}_tabular_data_test.tsv
# and writes:
#   combined/{cond}_tabular_data_train_with_pca.tsv
#   combined/{cond}_tabular_data_test_with_pca.tsv
#
# USAGE (example)
# ---------------
# bash run_condition_pipeline_reuse_pgen_and_optional_pca.sh \
#   --data-dir /lustre/isaac24/scratch/adas23/dbGapData/Emerge/EmergeTry3 \
#   --out-dir  /lustre/isaac24/scratch/adas23/dbGapData/Emerge \
#   --condition ckd \
#   --percent-test 15 \
#   --pgen-run-root /lustre/isaac24/scratch/adas23/dbGapData/Emerge/pca_runs/pca16_allgenotypes_20251216-013906/ \
#   --chr all \
#   --add-pca-coords \
#   --npc 16
#
set -euo pipefail

DATA_DIR=""
OUT_DIR=""
COND=""
PCT_TEST=""
CHR_OPT="all"

PGEN_RUN_ROOT=""
PGEN_PREFIX_SUFFIX="all"   # expects ${CHR}_${PGEN_PREFIX_SUFFIX}.pgen etc, e.g. chr1_all.*

THREADS=6
MEMORY_MB=35000
MAX_MISSING_PCT=0.02
ADD_PCA=0
NPC=16

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --condition) COND="$2"; shift 2 ;;
    --percent-test) PCT_TEST="$2"; shift 2 ;;
    --chr) CHR_OPT="$2"; shift 2 ;;
    --pgen-run-root) PGEN_RUN_ROOT="$2"; shift 2 ;;
    --pgen-prefix-suffix) PGEN_PREFIX_SUFFIX="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --memory-mb) MEMORY_MB="$2"; shift 2 ;;
    --add-pca-coords) ADD_PCA=1; shift 1 ;;
    --npc) NPC="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ -z "${DATA_DIR}" || -z "${OUT_DIR}" || -z "${COND}" || -z "${PCT_TEST}" || -z "${PGEN_RUN_ROOT}" ]]; then
  echo "Missing required args."
  echo "Required: --data-dir --out-dir --condition --percent-test --pgen-run-root"
  exit 1
fi

TS="$(date +%Y%m%d-%H%M%S)"
RUN_ROOT="${OUT_DIR}/${COND}_reusePGEN_${TS}"
mkdir -p "${RUN_ROOT}"

PLINK="/lustre/isaac24/scratch/adas23/dbGapData/Emerge/software/plink2"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PIPE_DIR="${SCRIPT_DIR}"

# -----------------------
# Step A: shared tables + splits
# -----------------------
SHARED="${RUN_ROOT}/shared"
mkdir -p "${SHARED}"

python "${PIPE_DIR}/01_prepare_shared_tables.py" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${SHARED}" \
  --condition "${COND}" \
  --percent-test "${PCT_TEST}"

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
# Sample ID validation (FAIL FAST) in case of too many missing samples in PGEN
# -----------------------
FIRST_CHR="${CHRS[0]}"
PSAM="${PGEN_RUN_ROOT}/${FIRST_CHR}/step_pgen/${FIRST_CHR}_${PGEN_PREFIX_SUFFIX}.psam"

if [[ ! -f "${PSAM}" ]]; then
  echo "[ERROR] Missing psam file for validation: ${PSAM}"
  exit 1
fi

TMPDIR="$(mktemp -d)"
awk 'NR>1{print $1}' "${PSAM}" | sort -u > "${TMPDIR}/psam.iids"
awk '{print $2}' "${SHARED}/train.keep" | sort -u > "${TMPDIR}/train.iids"
awk '{print $2}' "${SHARED}/test.keep"  | sort -u > "${TMPDIR}/test.iids"

comm -23 "${TMPDIR}/train.iids" "${TMPDIR}/psam.iids" > "${TMPDIR}/train.missing"
comm -23 "${TMPDIR}/test.iids"  "${TMPDIR}/psam.iids" > "${TMPDIR}/test.missing"

N_TRAIN=$(wc -l < "${TMPDIR}/train.iids")
N_TEST=$(wc -l < "${TMPDIR}/test.iids")
N_TOTAL=$((N_TRAIN + N_TEST))

N_TRAIN_MISS=$(wc -l < "${TMPDIR}/train.missing")
N_TEST_MISS=$(wc -l < "${TMPDIR}/test.missing")
N_TOTAL_MISS=$((N_TRAIN_MISS + N_TEST_MISS))

# fraction missing (as a decimal), computed safely with awk
MISS_FRAC="$(awk -v m="${N_TOTAL_MISS}" -v n="${N_TOTAL}" 'BEGIN{ if(n==0) print 1.0; else printf "%.6f", (m/n) }')"

if [[ "${N_TOTAL_MISS}" -gt 0 ]]; then
  echo "[WARN] Some train/test samples are missing from reused PGENs"
  echo "       Missing samples:"
  echo "         train.keep : ${N_TRAIN_MISS} / ${N_TRAIN}"
  echo "         test.keep  : ${N_TEST_MISS} / ${N_TEST}"
  echo "         total      : ${N_TOTAL_MISS} / ${N_TOTAL}  (frac=${MISS_FRAC}, max=${MAX_MISSING_PCT})"
  echo
  echo "First few missing IDs (if any):"
  { head -n 10 "${TMPDIR}/train.missing"; head -n 10 "${TMPDIR}/test.missing"; } | sed 's/^/  /'

  # Compare MISS_FRAC <= MAX_MISSING_PCT using awk (float compare)
  OK_TO_PROCEED="$(awk -v a="${MISS_FRAC}" -v b="${MAX_MISSING_PCT}" 'BEGIN{print (a<=b) ? 1 : 0}')"
  if [[ "${OK_TO_PROCEED}" -eq 1 ]]; then
    echo "[WARN] Missing fraction <= ${MAX_MISSING_PCT}; proceeding after filtering keep files to psam intersection."

    # Create filtered keep files (preserve original format: FID IID)
    awk 'NR==FNR{a[$1]=1; next} a[$2]==1{print $1 "\t" $2}' "${TMPDIR}/psam.iids" "${SHARED}/train.keep" > "${SHARED}/train.filtered.keep"
    awk 'NR==FNR{a[$1]=1; next} a[$2]==1{print $1 "\t" $2}' "${TMPDIR}/psam.iids" "${SHARED}/test.keep"  > "${SHARED}/test.filtered.keep"

    TRAIN_KEEP="${SHARED}/train.filtered.keep"
    TEST_KEEP="${SHARED}/test.filtered.keep"
  else
    echo "[ERROR] Missing fraction > ${MAX_MISSING_PCT}; refusing to proceed."
    rm -rf "${TMPDIR}"
    exit 1
  fi
else
  TRAIN_KEEP="${SHARED}/train.keep"
  TEST_KEEP="${SHARED}/test.keep"
  echo "[OK] All train/test samples exist in reused PGENs"
fi

rm -rf "${TMPDIR}"

# -----------------------
# Per-chrom pipeline (same as original after Step 2)
# -----------------------
for CHR in "${CHRS[@]}"; do
  CHR_DIR="${RUN_ROOT}/${CHR}"
  mkdir -p "${CHR_DIR}"/{logs,step_gwas,step_filter,step_uids,step_ld,step_dosage}

  LOG="${CHR_DIR}/logs/${CHR}_${COND}_${TS}.log"
  echo "[INFO] Processing ${CHR} -> ${CHR_DIR}" | tee -a "${LOG}"

  PGEN_IN_PREFIX="${PGEN_RUN_ROOT}/${CHR}/step_pgen/${CHR}_${PGEN_PREFIX_SUFFIX}"
  for EXT in pgen psam pvar.zst; do
    if [[ ! -f "${PGEN_IN_PREFIX}.${EXT}" ]]; then
      echo "[ERROR] Missing reused PGEN file: ${PGEN_IN_PREFIX}.${EXT}" | tee -a "${LOG}"
      exit 1
    fi
  done

  # 3) GWAS (train only)
  echo "[STEP] GWAS (train only)" | tee -a "${LOG}"
  "${PLINK}" \
    --pfile "${PGEN_IN_PREFIX}" vzs \
    --keep "${SHARED}/train.keep" \
    --pheno "${SHARED}/pheno.txt" \
    --pheno-name "$(echo "${COND}" | tr '[:upper:]' '[:lower:]')_PLINK" \
    --covar "${SHARED}/covar.txt" \
    --covar-name SEX_NUM,BMI_OBSERVATION_AGE,BODY_MASS_INDEX \
    --covar-variance-standardize \
    --glm hide-covar \
    --threads "${THREADS}" \
    --memory "${MEMORY_MB}" \
    --out "${CHR_DIR}/step_gwas/${CHR}_${COND}_gwas" \
    >> "${LOG}" 2>&1

  # 4) Filter GWAS -> candidate snplist
  echo "[STEP] Filter GWAS -> candidates" | tee -a "${LOG}"
  python "${PIPE_DIR}/02_filter_gwas.py" \
    --gwas "${CHR_DIR}/step_gwas/${CHR}_${COND}_gwas.$(echo "${COND}" | tr '[:upper:]' '[:lower:]')_PLINK.glm.logistic.hybrid" \
    --out-dir "${CHR_DIR}/step_filter" \
    --chr "${CHR}" \
    --condition "${COND}" \
    --p-thresh 1e-4 \
    --maf-min 0.01 \
    >> "${LOG}" 2>&1

  # 5) Make unique IDs PGEN (uids) for LD prune + dosage export
  echo "[STEP] Unique IDs PGEN" | tee -a "${LOG}"
  "${PLINK}" \
    --pfile "${PGEN_IN_PREFIX}" vzs \
    --set-all-var-ids @:#:\$r:\$a \
    --rm-dup force-first \
    --make-pgen vzs \
    --threads "${THREADS}" \
    --memory "${MEMORY_MB}" \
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
    --threads "${THREADS}" \
    --memory "${MEMORY_MB}" \
    >> "${LOG}" 2>&1

  # 6) Export dosage for TRAIN and TEST (same pruned SNPs)
  echo "[STEP] Export dosage train/test" | tee -a "${LOG}"
  "${PLINK}" \
    --pfile "${CHR_DIR}/step_uids/${CHR}_${COND}_uids" vzs \
    --extract "${CHR_DIR}/step_ld/${CHR}_${COND}_ld.prune.in" \
    --keep "${SHARED}/train.keep" \
    --export A \
    --out "${CHR_DIR}/step_dosage/${CHR}_${COND}_train" \
    --threads "${THREADS}" \
    --memory "${MEMORY_MB}" \
    >> "${LOG}" 2>&1

  "${PLINK}" \
    --pfile "${CHR_DIR}/step_uids/${CHR}_${COND}_uids" vzs \
    --extract "${CHR_DIR}/step_ld/${CHR}_${COND}_ld.prune.in" \
    --keep "${SHARED}/test.keep" \
    --export A \
    --out "${CHR_DIR}/step_dosage/${CHR}_${COND}_test" \
    --threads "${THREADS}" \
    --memory "${MEMORY_MB}" \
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

# -----------------------
# Optional: add PCA coords as features
# -----------------------
if [[ "${ADD_PCA}" -eq 1 ]]; then
  PCA_DIR="${PGEN_RUN_ROOT}/pca"
  PCA_TSV="${PCA_DIR}/pca${NPC}_with_race_ethnicity.tsv"

  echo "[STEP] Add PCA coords (PC1..PC${NPC}) from: ${PCA_TSV}"
  python "${PIPE_DIR}/06_add_pca_coords.py" \
    --pca-tsv "${PCA_TSV}" \
    --npc "${NPC}" \
    --train "${COMB}/$(echo "${COND}" | tr '[:upper:]' '[:lower:]')_tabular_data_train.tsv" \
    --test  "${COMB}/$(echo "${COND}" | tr '[:upper:]' '[:lower:]')_tabular_data_test.tsv" \
    --out-train "${COMB}/$(echo "${COND}" | tr '[:upper:]' '[:lower:]')_tabular_data_train_with_pca.tsv" \
    --out-test  "${COMB}/$(echo "${COND}" | tr '[:upper:]' '[:lower:]')_tabular_data_test_with_pca.tsv"
fi

echo "[DONE] Outputs in: ${RUN_ROOT}"