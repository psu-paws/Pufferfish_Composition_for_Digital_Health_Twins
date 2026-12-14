"""Build the continuous cohort (particles) for the "has diabetes?" secret. No binning here."""

import argparse
import os

import numpy as np
import pandas as pd

# entry name -> NHANES source column (after merge / derivation)
FEATURES = {
    "age": "RIDAGEYR",
    "sex": "RIAGENDR",
    "race": "RIDRETH3",
    "pir": "INDFMPIR",
    "height": "BMXHT",
    "weight": "BMXWT",
    "bmi": "BMXBMI",
    "waist": "BMXWAIST",
    "sbp": "SBP",          # mean of BPXOSY1-3
    "dbp": "DBP",          # mean of BPXODI1-3
    "tchol": "LBXTC",
    "hdl": "LBDHDD",
    "trig": "LBXTR",
    "hba1c": "LBXGH",
    "fpg": "LBXGLU",
    "diq010": "DIQ010",
}
CATEGORICAL = ["sex", "race", "diq010"]
PIR_DROP_THRESHOLD = 0.15  # drop 'pir' if its missingness alone removes > 15% of the cohort


SAS_ZERO_EPS = 1e-70


def read_xpt(raw_dir: str, name: str, cols: list) -> pd.DataFrame:
    df = pd.read_sas(os.path.join(raw_dir, f"{name}.xpt"), format="xport", encoding="infer")
    df = df[["SEQN"] + cols].copy()
    # pandas reads SAS-XPORT zeros as ~5.4e-79; restore exact 0 (else zero-weight rows pass "> 0")
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < SAS_ZERO_EPS, 0.0)
    return df


def derive_secret(diq010: pd.Series, hba1c: pd.Series, fpg: pd.Series) -> pd.Series:
    """s = diagnosed (DIQ010 == 1) OR HbA1c >= 6.5% OR fasting glucose >= 126 mg/dL."""
    return (diq010 == 1) | (hba1c >= 6.5) | (fpg >= 126)


def load_merged(raw_dir: str) -> pd.DataFrame:
    df = read_xpt(raw_dir, "P_DEMO", ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "INDFMPIR"])
    parts = [
        read_xpt(raw_dir, "P_BMX", ["BMXHT", "BMXWT", "BMXBMI", "BMXWAIST"]),
        read_xpt(raw_dir, "P_BPXO", ["BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"]),
        read_xpt(raw_dir, "P_TCHOL", ["LBXTC"]),
        read_xpt(raw_dir, "P_HDL", ["LBDHDD"]),
        read_xpt(raw_dir, "P_TRIGLY", ["LBXTR"]),
        read_xpt(raw_dir, "P_GHB", ["LBXGH"]),
        read_xpt(raw_dir, "P_GLU", ["LBXGLU", "WTSAFPRP"]),
        read_xpt(raw_dir, "P_DIQ", ["DIQ010"]),
    ]
    for p in parts:
        df = df.merge(p, on="SEQN", how="left")
    # mean of available readings (NaN if none)
    df["SBP"] = df[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1, skipna=True)
    df["DBP"] = df[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1, skipna=True)
    return df


def build_cohort(raw_dir: str):
    df = load_merged(raw_dir)
    log = [("all P_DEMO participants", len(df))]

    df = df[df["RIDAGEYR"] >= 20]
    log.append(("age >= 20", len(df)))
    df = df[df["WTSAFPRP"].fillna(0) > 0]
    log.append(("fasting-subsample weight WTSAFPRP > 0", len(df)))
    df = df[df["DIQ010"].isin([1, 2, 3])]
    log.append(("DIQ010 in {1,2,3} (drop 7/9/missing)", len(df)))

    cols = {k: v for k, v in FEATURES.items()}
    # how many rows each feature's missingness alone removes (among rows complete on all others)
    sole_loss = {}
    for k, c in cols.items():
        others = [v for kk, v in cols.items() if kk != k]
        complete_others = df[others].notna().all(axis=1)
        sole_loss[k] = int((complete_others & df[c].isna()).sum())
    n_complete_others_pir = int(df[[v for kk, v in cols.items() if kk != "pir"]].notna().all(axis=1).sum())
    pir_frac = sole_loss["pir"] / max(n_complete_others_pir, 1)
    dropped = []
    if pir_frac > PIR_DROP_THRESHOLD:
        cols.pop("pir")
        dropped.append("pir")

    df = df[df[list(cols.values())].notna().all(axis=1)]
    log.append(("complete cases on all entries" + (" (pir dropped)" if dropped else ""), len(df)))

    out = pd.DataFrame({k: df[v].to_numpy() for k, v in cols.items()})
    for k in CATEGORICAL:
        out[k] = out[k].astype(int)
    out.insert(0, "SEQN", df["SEQN"].astype(int).to_numpy())
    out["weight_svy"] = df["WTSAFPRP"].to_numpy()
    out["s"] = derive_secret(out["diq010"], out["hba1c"], out["fpg"]).astype(int)
    info = {"log": log, "sole_loss": sole_loss, "pir_frac": pir_frac,
            "n_complete_others_pir": n_complete_others_pir, "dropped": dropped}
    return out, info


def weighted_mean(x, w):
    return float(np.sum(x * w) / np.sum(w))


def write_report(cohort: pd.DataFrame, info: dict, path: str) -> None:
    w = cohort["weight_svy"].to_numpy()
    s = cohort["s"].to_numpy().astype(bool)
    lines = ["# Cohort report: NHANES 2017-Mar 2020 (P_), fasting subsample, adults 20+", ""]
    lines += ["## Filter steps", "", "| step | rows |", "|---|---|"]
    lines += [f"| {a} | {b} |" for a, b in info["log"]]
    lines += ["", "## Rows removed by each entry's missingness alone (among rows complete on all other entries)", "",
              "| entry | rows removed |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in info["sole_loss"].items()]
    lines += ["", f"pir alone removes {info['sole_loss']['pir']} / {info['n_complete_others_pir']} "
              f"= {info['pir_frac']:.1%} (threshold {PIR_DROP_THRESHOLD:.0%}) -> "
              f"{'DROPPED' if 'pir' in info['dropped'] else 'kept'}", ""]
    lines += ["## Secret: s = DIQ010==1 OR HbA1c>=6.5 OR FPG>=126", "",
              f"- n = {len(cohort)}, diabetic n = {int(s.sum())} (unweighted {s.mean():.1%})",
              f"- weighted prevalence = {weighted_mean(s, w):.1%}", ""]
    crit = pd.DataFrame({
        "diagnosed": cohort["diq010"] == 1,
        "hba1c>=6.5": cohort["hba1c"] >= 6.5,
        "fpg>=126": cohort["fpg"] >= 126,
    })
    combos = crit.value_counts().reset_index(name="n")
    combos = combos[combos[["diagnosed", "hba1c>=6.5", "fpg>=126"]].any(axis=1)]
    lines += ["### Which criteria hold (diabetic rows only)", "", "| diagnosed | HbA1c>=6.5 | FPG>=126 | n |", "|---|---|---|---|"]
    lines += [f"| {r['diagnosed']} | {r['hba1c>=6.5']} | {r['fpg>=126']} | {r['n']} |" for _, r in combos.iterrows()]
    lines += ["", f"DIQ010 = 3 (borderline): {(cohort['diq010'] == 3).sum()} rows (treated as not diagnosed)", ""]
    feats = [c for c in cohort.columns if c not in ("SEQN", "weight_svy", "s")]
    lines += ["## Features by secret (unweighted mean / median [min, max]; weighted mean)", "",
              "| entry | s=1 | s=0 | weighted mean s=1 | weighted mean s=0 |", "|---|---|---|---|---|"]
    for f in feats:
        x = cohort[f].to_numpy(dtype=float)
        def d(m):
            return f"{x[m].mean():.2f} / {np.median(x[m]):.2f} [{x[m].min():.1f}, {x[m].max():.1f}]"
        lines.append(f"| {f} | {d(s)} | {d(~s)} | {weighted_mean(x[s], w[s]):.2f} | {weighted_mean(x[~s], w[~s]):.2f} |")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--out", default="data/processed/cohort.parquet")
    ap.add_argument("--report", default="results/cohort_report.md")
    args = ap.parse_args()
    cohort, info = build_cohort(args.raw_dir)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cohort.to_parquet(args.out, index=False)
    write_report(cohort, info, args.report)
    for a, b in info["log"]:
        print(f"{b:6d}  {a}")
    print("dropped:", info["dropped"], "| diabetic:", int(cohort["s"].sum()), "of", len(cohort))
