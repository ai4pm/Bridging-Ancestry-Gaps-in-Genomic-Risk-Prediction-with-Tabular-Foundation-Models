import os, argparse, pandas as pd, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dosage-train", required=True)
    ap.add_argument("--dosage-test", required=True)
    ap.add_argument("--covar", required=True)
    ap.add_argument("--demo-extra", required=True)
    ap.add_argument("--pheno", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--chr", required=True)
    ap.add_argument("--prune-in", required=True)
    ap.add_argument("--gwas-filtered", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cond = args.condition.lower()

    # PLINK .raw dosage
    dtr = pd.read_csv(args.dosage_train, sep=r"\s+", dtype={"FID": str, "IID": str}, low_memory=False)
    dte = pd.read_csv(args.dosage_test,  sep=r"\s+", dtype={"FID": str, "IID": str}, low_memory=False)

    drop_cols = [c for c in ["PAT","MAT","SEX","PHENOTYPE"] if c in dtr.columns]
    dtr = dtr.drop(columns=drop_cols)
    dte = dte.drop(columns=drop_cols)

    cov = pd.read_csv(args.covar, sep="\t", dtype={"FID": str, "IID": str}).replace("NA", np.nan)
    demo = pd.read_csv(args.demo_extra, sep="\t", dtype={"FID": str, "IID": str}).replace("NA", np.nan)
    ph = pd.read_csv(args.pheno, sep="\t", dtype={"FID": str, "IID": str})

    # PLINK coding: 1=control,2=case -> label 0/1
    ph[f"{cond}_LABEL"] = ph[f"{cond}_PLINK"].map({1: 0, 2: 1}).astype("Int64")

    # Merge non-dosage columns
    base = cov.merge(demo, on=["FID","IID"], how="left").merge(ph[["FID","IID",f"{cond}_LABEL"]], on=["FID","IID"], how="left")

    tr = dtr.merge(base, on=["FID","IID"], how="left").dropna(subset=[f"{cond}_LABEL"]).copy()
    te = dte.merge(base, on=["FID","IID"], how="left").dropna(subset=[f"{cond}_LABEL"]).copy()

    # Write per-chr tabular
    out_train = os.path.join(args.out_dir, f"{args.chr}_{cond}_tabular_data_train.tsv")
    out_test  = os.path.join(args.out_dir, f"{args.chr}_{cond}_tabular_data_test.tsv")
    tr.to_csv(out_train, sep="\t", index=False)
    te.to_csv(out_test, sep="\t", index=False)

    # SNP info table for the pruned SNP set
    prune_ids = pd.read_csv(args.prune_in, header=None, names=["NEWID"])
    gwasf = pd.read_csv(args.gwas_filtered, sep="\t", dtype={"CHROM": str})
    gwasf["NEWID"] = gwasf["CHROM"].astype(str) + ":" + gwasf["POS"].astype(str) + ":" + gwasf["REF"].astype(str) + ":" + gwasf["ALT"].astype(str)
    snpinfo = gwasf.merge(prune_ids, on="NEWID", how="inner").copy()
    snpinfo.insert(0, "CHR_FOLDER", args.chr)

    cols_keep = [c for c in ["CHR_FOLDER","CHROM","POS","ID","REF","ALT","A1","A1_FREQ","OR","LOG(OR)_SE","Z_STAT","P","NEWID"] if c in snpinfo.columns]
    snpinfo = snpinfo[cols_keep].copy()

    out_snpinfo = os.path.join(args.out_dir, f"{args.chr}_{cond}_snp_info.tsv")
    snpinfo.to_csv(out_snpinfo, sep="\t", index=False)

if __name__ == "__main__":
    main()
