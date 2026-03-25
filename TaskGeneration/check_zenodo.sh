curl -sS "https://zenodo.org/api/deposit/depositions/18309187?access_token=$ZENODO_TOKEN" > dep_18309187.json
head -c 500 dep_18309187.json; echo
python - <<'PY'
import json
d=json.load(open("dep_18309187.json"))
print("id:", d["id"])
print("files:", [f.get("filename") for f in d.get("files", [])])
for f in d.get("files", []):
    print(f.get("filename"), "size:", f.get("filesize"))
print("bucket:", d["links"]["bucket"])
PY