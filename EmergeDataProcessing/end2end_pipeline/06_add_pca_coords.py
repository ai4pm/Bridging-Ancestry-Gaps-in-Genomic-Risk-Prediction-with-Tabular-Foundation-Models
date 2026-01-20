import argparse
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pca-tsv", required=True, help="pca{npc}_with_race_ethnicity.tsv")
    ap.add_argument("--npc", type=int, required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-test", required=True)
    args = ap.parse_args()

    npc = args.npc
    pc_cols = [f"PC{i}" for i in range(1, npc + 1)]

    # Load PCA file (IID is the join key)
    pca = pd.read_csv(args.pca_tsv, sep="\t", dtype={"IID": str}, low_memory=False)
    missing_cols = [c for c in (["IID"] + pc_cols) if c not in pca.columns]
    if missing_cols:
        raise SystemExit(f"[ERROR] PCA TSV missing required columns: {missing_cols}")

    pca = pca[["IID"] + pc_cols].copy()

    def add_pcs(in_path: str, out_path: str, label: str):
        df = pd.read_csv(in_path, sep="\t", dtype={"FID": str, "IID": str}, low_memory=False)
        if "IID" not in df.columns:
            raise SystemExit(f"[ERROR] {label} file missing IID column: {in_path}")

        merged = df.merge(pca, on="IID", how="left")

        # Fail fast if any PCA is missing
        miss_mask = merged[pc_cols[0]].isna()
        n_miss = int(miss_mask.sum())
        if n_miss > 0:
            miss_iids = merged.loc[miss_mask, "IID"].astype(str).head(20).tolist()
            raise SystemExit(
                f"[ERROR] {label}: missing PCA coords for {n_miss} samples (showing up to 20 IIDs): {miss_iids}"
            )

        merged.to_csv(out_path, sep="\t", index=False)

    add_pcs(args.train, args.out_train, "TRAIN")
    add_pcs(args.test, args.out_test, "TEST")

if __name__ == "__main__":
    main()
