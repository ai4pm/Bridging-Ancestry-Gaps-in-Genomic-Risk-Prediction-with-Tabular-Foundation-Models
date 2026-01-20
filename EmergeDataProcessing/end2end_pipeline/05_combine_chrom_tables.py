import os, glob, argparse, pandas as pd

def merge_tables(paths):
    # merge on FID,IID; keep covariates/label once; dosage columns accumulate
    df = None
    for p in paths:
        cur = pd.read_csv(p, sep="\t", dtype={"FID": str, "IID": str}, low_memory=False)
        if df is None:
            df = cur
        else:
            keep_keys = ["FID","IID"]
            non_dos = [c for c in cur.columns if (c in keep_keys) or (":" not in c)]
            dos = [c for c in cur.columns if ":" in c]
            # drop repeated non-dos columns (except keys)
            cur2 = cur[keep_keys + dos].copy()
            df = df.merge(cur2, on=keep_keys, how="inner")
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cond = args.condition.lower()

    train_paths = sorted(glob.glob(os.path.join(args.run_root, "chr*", "step_dosage", f"chr*_{cond}_tabular_data_train.tsv")))
    test_paths  = sorted(glob.glob(os.path.join(args.run_root, "chr*", "step_dosage", f"chr*_{cond}_tabular_data_test.tsv")))
    snp_paths   = sorted(glob.glob(os.path.join(args.run_root, "chr*", "step_dosage", f"chr*_{cond}_snp_info.tsv")))

    train = merge_tables(train_paths)
    test  = merge_tables(test_paths)
    snpinfo = pd.concat([pd.read_csv(p, sep="\t", dtype={"CHROM": str}) for p in snp_paths], ignore_index=True)

    out_train = os.path.join(args.out_dir, f"{cond}_tabular_data_train.tsv")
    out_test  = os.path.join(args.out_dir, f"{cond}_tabular_data_test.tsv")
    out_snp   = os.path.join(args.out_dir, f"{cond}_snp_info.tsv")

    train.to_csv(out_train, sep="\t", index=False)
    test.to_csv(out_test, sep="\t", index=False)
    snpinfo.to_csv(out_snp, sep="\t", index=False)

if __name__ == "__main__":
    main()
