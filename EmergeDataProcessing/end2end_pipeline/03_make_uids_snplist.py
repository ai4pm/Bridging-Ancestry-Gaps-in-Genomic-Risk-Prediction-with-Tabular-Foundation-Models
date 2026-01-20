import argparse, pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filtered", required=True)
    ap.add_argument("--out-snplist", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.filtered, sep="\t", dtype={"CHROM": str})
    df["NEWID"] = df["CHROM"].astype(str) + ":" + df["POS"].astype(str) + ":" + df["REF"].astype(str) + ":" + df["ALT"].astype(str)
    df["NEWID"].drop_duplicates().to_csv(args.out_snplist, index=False, header=False)

if __name__ == "__main__":
    main()
