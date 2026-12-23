from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_98_PATH = PROJECT_ROOT / "data_processed" / "barro_1989_sample_98.csv"
OUT_REGS_PATH = PROJECT_ROOT / "outputs" / "replicated_regressions.csv"
OUT_CORR_PATH = PROJECT_ROOT / "outputs" / "residual_correlations.csv"


def fit_model(
    df: pd.DataFrame,
    table_name: str,
    model_id: str,
    y_col: str,
    x_cols: list[str],
    weight_col: str | None = None,
    extra_note: str = "",
) -> tuple[list[dict], pd.Series]:
    """Fit OLS (with White HC0 SEs) or WLS and return long-form rows + residuals."""
    available_x = [c for c in x_cols if c in df.columns and df[c].notna().sum() > 0]
    omitted_x = [c for c in x_cols if c not in available_x]

    cols_needed = [y_col] + available_x + ([weight_col] if weight_col else [])
    sub = df[cols_needed].dropna().copy()

    y = sub[y_col].astype(float)
    X = sm.add_constant(sub[available_x].astype(float), has_constant="add")

    if weight_col:
        w = sub[weight_col].astype(float)
        res = sm.WLS(y, X, weights=w).fit()
        se_series = res.bse
        wt_label = f"weight={weight_col}"
    else:
        res = sm.OLS(y, X).fit(cov_type="HC0")
        se_series = res.bse
        wt_label = "unweighted (White HC0)"

    note_parts = [wt_label]
    if omitted_x:
        note_parts.append(f"omitted_panel_cols={','.join(omitted_x)}")
    if extra_note:
        note_parts.append(extra_note)
    full_note = " | ".join(note_parts)

    rows = []
    for term in res.params.index:
        rows.append({
            "table": table_name,
            "model_id": model_id,
            "dep_var": y_col,
            "term": term,
            "coef": float(res.params[term]),
            "se": float(se_series[term]),
            "t_stat": float(res.tvalues[term]),
            "p_val": float(res.pvalues[term]),
            "n_obs": int(res.nobs),
            "r2": float(res.rsquared),
            "sigma": float(np.sqrt(res.scale)),
            "notes": full_note,
        })

    resid_full = pd.Series(np.nan, index=df.index, name=f"{table_name}_{model_id}")
    resid_full.loc[sub.index] = res.resid
    return rows, resid_full


def main() -> None:
    if not SAMPLE_98_PATH.exists():
        raise FileNotFoundError(f"Missing processed dataset: {SAMPLE_98_PATH}")

    df = pd.read_csv(SAMPLE_98_PATH)

    # Weights used in Table 1 regressions (6) and (7)
    weights_df = pd.DataFrame(
    {
        "wt_sqrt_gdp60": np.sqrt(df["GDP60"].clip(lower=0)),
        "wt_sqrt_pop": np.sqrt(df["pop60"].clip(lower=0)),
    },
    index=df.index,
)
    df = pd.concat([df, weights_df], axis=1)
    
    # Subsamples
    df_gt1 = df[df["gt_1000_60"] == 1].copy()
    df_76 = df[df["in_76_sample"] == 1].copy()

    base_growth_x = ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV"]
    all_rows: list[dict] = []
    resids: dict[str, pd.Series] = {}

    # --- TABLE 1: Growth Regressions (1) - (14) ---
    t1_specs = [
        (df, "(1)", "GR6085", base_growth_x, None, "Baseline growth 1960-85"),
        (df, "(2)", "GR6085", ["GDP60", "GDP60SQ", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV"], None, "Quadratic GDP60"),
        (df, "(3)", "GR7085", base_growth_x, None, "Growth 1970-85"),
        (df, "(4)", "GR7085", ["GDP60", "GDP70", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV"], None, "Growth 1970-85 with GDP60 & GDP70"),
        (df_gt1, "(5)", "GR6085", base_growth_x, None, "GDP60 > $1,000 subsample"),
        (df, "(6)", "GR6085", base_growth_x, "wt_sqrt_gdp60", "Weighted by sqrt(GDP60)"),
        (df, "(7)", "GR6085", base_growth_x, "wt_sqrt_pop", "Weighted by sqrt(POP60)"),
        (df, "(8)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV"], None, "1950 schooling not in BARLEE(1) panel"),
        (df, "(9)", "GR7085", ["GDP60", "SEC60", "PRIM60", "SEC70", "PRIM70", "g_c_y", "REV", "ASSASS", "PPI60DEV"], None, "1960 & 1970 schooling"),
        (df, "(10)", "GR6085", ["GDP60", "SEC60", "PRIM60", "STTEAPRI", "g_c_y", "REV", "ASSASS", "PPI60DEV"], None, "Primary pupil-teacher ratio"),
        (df, "(11)", "GR6085", ["GDP60", "SEC60", "PRIM60", "STTEAPRI", "STTEASEC", "g_c_y", "REV", "ASSASS", "PPI60DEV"], None, "Primary & secondary pupil-teacher ratios"),
        (df, "(12)", "GR6085", ["GDP60", "SEC60", "PRIM60", "LIT60", "g_c_y", "REV", "ASSASS", "PPI60DEV"], None, "LIT60 not in BARLEE(1) panel"),
        (df, "(13)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "SOC", "MIXED"], None, "SOC/MIXED not in BARLEE(1) panel"),
        (df, "(14)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "AFRICA", "LAT_AMER"], None, "Regional dummies AFRICA & LAT_AMER"),
    ]
    for sub_df, mid, yv, xv, wv, note in t1_specs:
        r_rows, r_ser = fit_model(sub_df, "Table 1", mid, yv, xv, wv, note)
        all_rows.extend(r_rows)
        resids[f"T1_{mid}"] = r_ser

    # --- TABLE 2: Fertility & Population Growth (15) - (19) ---
    base_fert_x = ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV"]
    t2_specs = [
        (df, "(15)", "FERTNET_proxy", base_fert_x, "Using FERTNET_proxy"),
        (df, "(16)", "FERT", base_fert_x + ["MORT04_proxy"], "Using MORT04_proxy (infant mortality)"),
        (df, "(17)", "FERTNET_proxy", base_fert_x + ["MORT04_proxy"], "Using FERTNET_proxy & MORT04_proxy"),
        (df, "(18)", "GPOP6085", base_fert_x, "Population growth 1960-85"),
        (df, "(19)", "FERTNET_proxy", base_fert_x + ["AFRICA", "LAT_AMER"], "Using FERTNET_proxy + regional dummies"),
    ]
    for sub_df, mid, yv, xv, note in t2_specs:
        r_rows, r_ser = fit_model(sub_df, "Table 2", mid, yv, xv, None, note)
        all_rows.extend(r_rows)
        resids[f"T2_{mid}"] = r_ser

    # --- TABLE 3: Investment Ratios (20) - (23) ---
    base_inv_x = ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "PPPI60"]
    t3_specs = [
        (df_76, "(20)", "i_priv_y", base_inv_x, "76-country sample; private investment ratio"),
        (df_76, "(21)", "i_priv_y", base_inv_x + ["AFRICA", "LAT_AMER"], "76-country sample + regional dummies"),
        (df, "(22)", "i_y", base_inv_x, "98-country sample; total investment ratio"),
        (df, "(23)", "i_y", base_inv_x + ["AFRICA", "LAT_AMER"], "98-country sample + regional dummies"),
    ]
    for sub_df, mid, yv, xv, note in t3_specs:
        r_rows, r_ser = fit_model(sub_df, "Table 3", mid, yv, xv, None, note)
        all_rows.extend(r_rows)
        resids[f"T3_{mid}"] = r_ser

    # --- TABLE 4: Growth & Investment / Fertility Interactions (24) - (29) ---
    t4_specs = [
        (df, "(24)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "i_y"], "Growth with i_y"),
        (df, "(25)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "i_y", "FERTNET_proxy"], "Growth with i_y & FERTNET_proxy"),
        (df_76, "(26)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "g_i_y"], "76-country sample with g_i_y"),
        (df_76, "(27)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "i_y_7085", "g_i_y"], "76-country sample with i_y_7085 & g_i_y"),
        (df_76, "(28)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "g_i_i"], "76-country sample with g_i_i"),
        (df, "(29)", "GR6085", ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS", "PPI60DEV", "i_y", "FERTNET_proxy", "AFRICA", "LAT_AMER"], "Full interaction + regional dummies"),
    ]
    for sub_df, mid, yv, xv, note in t4_specs:
        r_rows, r_ser = fit_model(sub_df, "Table 4", mid, yv, xv, None, note)
        all_rows.extend(r_rows)
        resids[f"T4_{mid}"] = r_ser

    df_regs = pd.DataFrame(all_rows)
    OUT_REGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_regs.to_csv(OUT_REGS_PATH, index=False)

    # Cross-equation residual correlations discussed on p. 15 of the paper
    corr_pairs = [
        ("T1_(1) vs T3_(22) [GR6085 vs i_y]", resids["T1_(1)"], resids["T3_(22)"], "+0.32"),
        ("T1_(1) vs T2_(15) [GR6085 vs FERTNET]", resids["T1_(1)"], resids["T2_(15)"], "-0.26"),
        ("T1_(1) vs T3_(20) [GR6085 vs i_priv_y (76)]", resids["T1_(1)"], resids["T3_(20)"], "+0.40"),
    ]
    corr_rows = []
    for label, s1, s2, paper_val in corr_pairs:
        pair_df = pd.concat([s1, s2], axis=1).dropna()
        r_val = float(pair_df.iloc[:, 0].corr(pair_df.iloc[:, 1]))
        corr_rows.append({
            "pair": label,
            "n_pairs": int(len(pair_df)),
            "rep_corr": round(r_val, 4),
            "paper_corr": paper_val,
        })
    df_corr = pd.DataFrame(corr_rows)
    df_corr.to_csv(OUT_CORR_PATH, index=False)

    print(f"Saved replicated regressions: {OUT_REGS_PATH} ({len(df_regs)} rows across 29 models)")
    print("\n--- Key Convergence & Human Capital Estimates (Table 1 Models 1-5) ---")
    key_terms = df_regs[
        (df_regs["table"] == "Table 1")
        & (df_regs["model_id"].isin(["(1)", "(2)", "(3)", "(4)", "(5)"]))
        & (df_regs["term"].isin(["GDP60", "GDP60SQ", "SEC60", "PRIM60", "g_c_y"]))
    ][["model_id", "dep_var", "term", "coef", "se", "n_obs", "r2"]]
    print(key_terms.to_string(index=False))

    print("\n--- Residual Correlations ---")
    print(df_corr.to_string(index=False))


if __name__ == "__main__":
    main()