import os, argparse, numpy as np, pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gwas", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chr", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--p-thresh", type=float, default=1e-4)
    ap.add_argument("--maf-min", type=float, default=0.01)
    args = ap.parse_args()

    gwas = pd.read_csv(args.gwas, sep=r"\s+", dtype={"#CHROM": str}, low_memory=False)
    if "#CHROM" in gwas.columns:
        gwas = gwas.rename(columns={"#CHROM": "CHROM"})

    for c in ["P","A1_FREQ","OR","OBS_CT"]:
        if c in gwas.columns:
            gwas[c] = pd.to_numeric(gwas[c], errors="coerce")

    gwas = gwas.dropna(subset=["P","A1_FREQ"]).copy()
    gwas = gwas[(gwas["TEST"]=="ADD") &
                (gwas["A1_FREQ"] >= args.maf_min) &
                (gwas["A1_FREQ"] <= 1-args.maf_min) &
                (gwas["P"] < args.p_thresh)].copy()

    gwas["NEGLOG10P"] = -np.log10(gwas["P"].clip(lower=np.nextafter(0,1)))

    out_filtered = os.path.join(args.out_dir, f"{args.chr}_{args.condition}_gwas_filtered.tsv")
    out_snplist  = os.path.join(args.out_dir, f"{args.chr}_{args.condition}_candidates.snplist")
    out_top      = os.path.join(args.out_dir, f"{args.chr}_{args.condition}_top100.tsv")

    gwas.sort_values("P").to_csv(out_filtered, sep="\t", index=False)
    gwas["ID"].astype(str).drop_duplicates().to_csv(out_snplist, index=False, header=False)
    gwas.sort_values("P").head(100).to_csv(out_top, sep="\t", index=False)

if __name__ == "__main__":
    main()
