import os, argparse, numpy as np, pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--condition", required=True)   # e.g. t2d
    ap.add_argument("--percent-test", type=float, required=True)
    args = ap.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir
    cond = args.condition.lower()
    pct_test = args.percent_test

    # Load core phenotype tables (as you already do)
    demo = pd.read_csv(os.path.join(data_dir, "phs001584.v2.pht010215.v1.p2.c1.eMERGE_III_HRC_Demographics.GRU.txt.gz"),
                       sep="\t", comment="#")
    casectl = pd.read_csv(os.path.join(data_dir, "phs001584.v2.pht009072.v2.p2.c1.eMERGE_III_HRC_CaseControl.GRU.txt.gz"),
                          sep="\t", comment="#")
    bmi = pd.read_csv(os.path.join(data_dir, "phs001584.v2.pht009071.v2.p2.c1.eMERGE_III_HRC_BMI.GRU.txt.gz"),
                      sep="\t", comment="#")

    # sample_info manifest (maps Subject_ID <-> Sample_ID; they match here)
    manifest_path = os.path.join(
        data_dir, "phg001416.v1_FINAL",
        "phg001416.v1.NHGRI_eMERGE_III_HRC_Imputed_v2.sample-info.MULTI",
        "phg001416.v1_release_manifest.txt"
    )
    sample_info = pd.read_csv(manifest_path, sep="\t", comment="#")

    # Build phenotype frame for this condition
    cc_col = f"CASE_CONTROL_{cond.upper()}"
    if cc_col not in casectl.columns:
        raise ValueError(f"Missing {cc_col} in case/control table")

    pheno = casectl[["SUBJECT_ID", cc_col]].copy()

    pheno = pheno.merge(
        demo[["SUBJECT_ID", "YEAR_BIRTH", "SEX", "RACE", "ETHNICITY"]],
        on="SUBJECT_ID", how="left"
    )

    bmi_first = (bmi.sort_values(["SUBJECT_ID", "VISIT_NUMBER"])
                   .groupby("SUBJECT_ID", as_index=False)
                   .first()[["SUBJECT_ID", "BMI_OBSERVATION_AGE", "BODY_MASS_INDEX"]])
    pheno = pheno.merge(bmi_first, on="SUBJECT_ID", how="left")

    # Map Subject_ID -> Sample_ID
    map_subj_sample = sample_info[["Subject_ID", "Sample_ID"]].drop_duplicates()
    map_subj_sample["Subject_ID"] = map_subj_sample["Subject_ID"].astype(str)
    pheno["SUBJECT_ID"] = pheno["SUBJECT_ID"].astype(str)

    pheno = pheno.merge(map_subj_sample, left_on="SUBJECT_ID", right_on="Subject_ID", how="inner")

    # Condition code -> binary label (dbGaP codes)
    pheno["LABEL01"] = pheno[cc_col].map({"C99269": 1, "C99270": 0})

    # If strict controls are too few, top-up controls by sampling from probable/neither
    n_case = int((pheno[cc_col] == "C99269").sum())
    n_ctrl = int((pheno[cc_col] == "C99270").sum())
    if n_ctrl < 0.2 * n_case:
        target_ctrl = int(round(0.8 * n_case))  # controls = 80% of cases
        need = max(0, target_ctrl - n_ctrl)
        pool_mask = pheno[cc_col].isin(["C99272", "C99273"]) & pheno["LABEL01"].isna()
        pool_idx = pheno.index[pool_mask].to_numpy()

        if need > 0 and pool_idx.size > 0:
            rng = np.random.default_rng(42)
            take = min(need, pool_idx.size)
            chosen = rng.choice(pool_idx, size=take, replace=False)
            pheno.loc[chosen, "LABEL01"] = 0
    pheno = pheno.dropna(subset=["LABEL01"]).copy()

    # PLINK phenotype coding: 1=control, 2=case
    pheno["FID"] = "0"
    pheno["IID"] = pheno["Sample_ID"].astype(str)
    pheno[f"{cond}_PLINK"] = pheno["LABEL01"].map({0.0: 1, 1.0: 2}).astype(int)

    # Sex numeric for covariates (kept small)
    sex_map = {"C46109": 1, "C46110": 2}  # male=1 female=2
    pheno["SEX_NUM"] = pheno["SEX"].map(sex_map)

    # Deterministic split: fixed seed
    rng = np.random.default_rng(42)
    iids = pheno["IID"].unique()
    rng.shuffle(iids)
    n_test = int(round(len(iids) * (pct_test / 100.0)))
    test_iids = set(iids[:n_test])
    train_iids = set(iids[n_test:])

    train = pheno[pheno["IID"].isin(train_iids)].copy()
    test = pheno[pheno["IID"].isin(test_iids)].copy()

    # Write keep files (FID IID, no header)
    train[["FID","IID"]].to_csv(os.path.join(out_dir, "train.keep"), sep="\t", index=False, header=False)
    test[["FID","IID"]].to_csv(os.path.join(out_dir, "test.keep"), sep="\t", index=False, header=False)

    # Shared phenotype file
    pheno_out = pheno[["FID","IID", f"{cond}_PLINK"]].copy()
    pheno_out.to_csv(os.path.join(out_dir, "pheno.txt"), sep="\t", index=False)

    # Covariates used in GWAS (you requested NOT to include YEAR_BIRTH/RACE/ETHNICITY)
    covar_out = pheno[["FID","IID","SEX_NUM","BMI_OBSERVATION_AGE","BODY_MASS_INDEX"]].copy()
    covar_out = covar_out.replace({np.nan: "NA", "": "NA"})
    covar_out.to_csv(os.path.join(out_dir, "covar.txt"), sep="\t", index=False)

    # Extra columns you want retained in final tabular datasets
    demo_extra = pheno[["FID","IID","YEAR_BIRTH","RACE","ETHNICITY"]].copy()
    demo_extra = demo_extra.replace({np.nan: "NA", "": "NA"})
    demo_extra.to_csv(os.path.join(out_dir, "demo_extra.txt"), sep="\t", index=False)

    # Small summary
    with open(os.path.join(out_dir, "split_summary.txt"), "w") as f:
        f.write(f"condition={cond}\n")
        f.write(f"total_iids={len(iids)}\n")
        f.write(f"train_iids={len(train_iids)}\n")
        f.write(f"test_iids={len(test_iids)}\n")
        f.write(f"train_cases={int(train['LABEL01'].sum())}\n")
        f.write(f"train_controls={int((train['LABEL01']==0).sum())}\n")
        f.write(f"test_cases={int(test['LABEL01'].sum())}\n")
        f.write(f"test_controls={int((test['LABEL01']==0).sum())}\n")

if __name__ == "__main__":
    main()
