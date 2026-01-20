#!/bin/bash
#SBATCH --job-name=zenodo_upload
#SBATCH --time=02:00:00
#SBATCH --mem=1G
#SBATCH --cpus-per-task=1
#SBATCH --output=zenodo_upload.%j.out
#SBATCH --error=zenodo_upload.%j.err

set -euo pipefail

# ---- EDIT THIS: path to your tarball (or run sbatch from the same dir) ----
FILE="InstructionTuneData.tar.xz"

# ---- safety checks ----
if [[ -z "${ZENODO_TOKEN:-}" ]]; then
  echo "ERROR: ZENODO_TOKEN is not set in the job environment."
  echo "Fix: add 'export ZENODO_TOKEN=...' to ~/.bashrc OR put it in this script."
  exit 1
fi

if [[ ! -f "$FILE" ]]; then
  echo "ERROR: file not found: $FILE"
  echo "Run: ls -lh"
  exit 1
fi

echo "Using file: $FILE"
echo "File size:"
ls -lh "$FILE"

# ---- 1) create draft deposition ----
echo "Creating Zenodo draft deposition..."
DEP_JSON="$(mktemp)"
curl -sS --fail \
  -H "Content-Type: application/json" \
  -X POST "https://zenodo.org/api/deposit/depositions?access_token=${ZENODO_TOKEN}" \
  -d '{}' > "$DEP_JSON"

# Parse id + bucket using python (no jq needed)
read -r DEPOSITION_ID BUCKET_URL <<EOF
$(python - <<PY
import json
with open("$DEP_JSON") as f:
    d = json.load(f)
print(d["id"], d["links"]["bucket"])
PY
)
EOF

echo "Draft deposition created."
echo "DEPOSITION_ID=$DEPOSITION_ID"
echo "BUCKET_URL=$BUCKET_URL"

# ---- 2) upload file to bucket ----
echo "Uploading to Zenodo (this can take a while)..."
curl --fail -L \
  -X PUT \
  --upload-file "$FILE" \
  "${BUCKET_URL}/$(basename "$FILE")?access_token=${ZENODO_TOKEN}"

echo "Upload finished."

# ---- 3) print useful links ----
echo ""
echo "Open this to view/edit the draft in Zenodo:"
echo "https://zenodo.org/deposit/${DEPOSITION_ID}"
echo ""
echo "If you want to verify via API:"
echo "curl -sS \"https://zenodo.org/api/deposit/depositions/${DEPOSITION_ID}?access_token=\$ZENODO_TOKEN\" | head"
