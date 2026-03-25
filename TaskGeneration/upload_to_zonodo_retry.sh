BUCKET_URL="https://zenodo.org/api/files/592c3c33-11a8-4eb0-882e-28293d1f21b2"
FILE="InstructionTuneData.tar.xz"

curl -L --fail --progress-bar \
  --connect-timeout 30 --speed-time 120 --speed-limit 1024 \
  --retry 50 --retry-delay 120 --retry-connrefused \
  -X PUT \
  --upload-file "$FILE" \
  "${BUCKET_URL}/$(basename "$FILE")?access_token=${ZENODO_TOKEN}"