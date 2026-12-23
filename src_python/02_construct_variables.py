from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = PROJECT_ROOT / "data_processed" / "barro_lee_1994_panel_138_countries.csv"
DESC_STATS_PATH = PROJECT_ROOT / "data_available" / "descriptive_statistics.csv"
COUNTRY_SAMPLE_PATH = PROJECT_ROOT / "data_available" / "country_sample.csv"
OUT_98_PATH = PROJECT_ROOT / "data_processed" / "barro_1989_sample_98.csv"
AUDIT_PATH = PROJECT_ROOT / "outputs" / "table5_audit.csv"


def main() -> None:
    if not PANEL_PATH.exists():
        raise FileNotFoundError(f"Missing panel file: {PANEL_PATH}")

    df = pd.read_csv(PANEL_PATH)

    # 1. Filter to Barro's 98-country sample
    df98 = df[df["bigsmpl"] == 1].copy().reset_index(drop=True)
    assert len(df98) == 98, f"Expected 98 countries, got {len(df98)}"

    # 2. Construct core income & growth variables (GDP in $1,000s of 1980 international prices, SH v4.0)
    df98["GDP60"] = df98["gdpsh460"] / 1000.0
    df98["GDP70"] = df98["gdpsh470"] / 1000.0
    df98["GDP85"] = df98["gdpsh485"] / 1000.0
    df98["GDP60SQ"] = df98["GDP60"] ** 2

    # Annualized log growth rates: 1960-1985 (25 yrs) and 1970-1985 (15 yrs)
    df98["GR6085"] = (np.log(df98["gdpsh485"]) - np.log(df98["gdpsh460"])) / 25.0
    df98["GR7085"] = (np.log(df98["gdpsh485"]) - np.log(df98["gdpsh470"])) / 15.0

    # 3. Schooling & human capital proxies
    df98["SEC60"] = df98["s60"]
    df98["SEC70"] = df98["s70"]
    df98["SEC85"] = df98["s85"]
    df98["PRIM60"] = df98["p60"]
    df98["PRIM70"] = df98["p70"]
    df98["PRIM85"] = df98["p85"]
    df98["STTEAPRI"] = df98["teapri60"]
    df98["STTEASEC"] = df98["teasec60"]

    # 4. Investment & fiscal ratios (SH v4.0 5-year sub-periods 1..5 = 1960-84; 3..5 = 1970-84)
    inv_all_cols = ["invsh41", "invsh42", "invsh43", "invsh44", "invsh45"]
    inv_7085_cols = ["invsh43", "invsh44", "invsh45"]
    gvx_7085_cols = ["gvxdxe43", "gvxdxe44", "gvxdxe45"]

    df98["i_y"] = df98[inv_all_cols].mean(axis=1)
    df98["i_y_7085"] = df98[inv_7085_cols].mean(axis=1)
    df98["g_c_y"] = df98[gvx_7085_cols].mean(axis=1)

    # Public investment (5-year sub-periods 3..5) and private investment residual where available
    gpub_7085_cols = ["ggcfd3", "ggcfd4", "ggcfd5"]
    df98["g_i_y"] = df98[gpub_7085_cols].mean(axis=1)
    df98["i_priv_y"] = df98["i_y_7085"] - df98["g_i_y"]
    df98["g_i_i"] = np.where(
        df98["i_y_7085"] > 0, df98["g_i_y"] / df98["i_y_7085"], np.nan
    )

    # 5. Fertility, mortality & population growth
    df98["FERT"] = df98[["fert65", "fert85"]].mean(axis=1)
    # Note: fert.prn contains infant mortality (0-1), not under-5 mortality (MORT04)
    df98["MORT04_proxy"] = df98[["mort65", "mort85"]].mean(axis=1)
    df98["FERTNET_proxy"] = df98["FERT"] * (1.0 - df98["MORT04_proxy"])
    df98["GPOP6085"] = df98[["gpop1", "gpop2", "gpop3", "gpop4", "gpop5"]].mean(axis=1)

    # 6. Political instability & regional dummies
    df98["REV"] = df98["revcoup"]
    df98["ASSASS"] = df98[["assassp1", "assassp2", "assassp3", "assassp4", "assassp5"]].mean(axis=1)
    df98["AFRICA"] = df98["safrica"].astype(float)
    df98["LAT_AMER"] = df98["laam"].astype(float)

    # 7. Variables not present as country-level columns in BARLEE(1) / extraction CSVs
    for missing_col in ["LIT60", "SOC", "MIXED", "PPPI60", "PPI60DEV", "PPPY60"]:
        df98[missing_col] = np.nan

    # Subsample indicators
    df98["in_76_sample"] = df98["i_priv_y"].notna().astype(int)
    df98["gt_1000_60"] = (df98["GDP60"] > 1.0).astype(int)

    if COUNTRY_SAMPLE_PATH.exists():
        df_cs = pd.read_csv(COUNTRY_SAMPLE_PATH)
        if (
            "table_6_id_published" in df_cs.columns
            and "included_in_76_country_sample_calculated" in df_cs.columns
        ):
            merged_cs = df98.merge(
                df_cs[
                    [
                        "table_6_id_published",
                        "included_in_76_country_sample_calculated",
                    ]
                ],
                left_on="bacode",
                right_on="table_6_id_published",
                how="left",
            )
            pub_76 = merged_cs["included_in_76_country_sample_calculated"].fillna(False).astype(bool)
            n_non_null_ipriv = int(df98["i_priv_y"].notna().sum())
            df98["in_76_sample"] = pub_76.astype(int)
            print(
                f"76-country sample set from country_sample.csv: "
                f"{df98['in_76_sample'].sum()}/98 countries "
                f"(non-null i_priv_y count: {n_non_null_ipriv})"
            )

    # Build Table 5 audit table from descriptive_statistics.csv (with fallback dict if missing)
    fallback_t5_98 = {
        "GR6085": (0.022, 0.019),
        "GR7085": (0.016, 0.023),
        "GDP60": (1.92, 1.81),
        "GDP85": (3.74, 3.59),
        "i_y": (0.190, 0.078),
        "i_y_7085": (0.196, 0.078),
        "g_c_y": (0.107, 0.053),
        "FERT": (4.70, 1.80),
        "GPOP6085": (0.0205, 0.0098),
        "SEC60": (0.23, 0.21),
        "PRIM60": (0.78, 0.31),
        "STTEAPRI": (36.5, 9.4),
        "STTEASEC": (19.6, 6.9),
        "REV": (0.18, 0.23),
        "ASSASS": (0.031, 0.086),
        "AFRICA": (0.276, 0.449),
        "LAT_AMER": (0.235, 0.426),
    }

    paper_t5_98 = {}
    if DESC_STATS_PATH.exists():
        df_desc = pd.read_csv(DESC_STATS_PATH)
        for _, row in df_desc.iterrows():
            v = str(row.get("variable", "")).strip()
            if v == "i/y (70-85)":
                v = "i_y_7085"
            elif v == "gC_y":
                v = "g_c_y"
            m_val = row.get("mean_98_country_sample_published")
            s_val = row.get("sd_98_country_sample_published")
            if pd.notna(m_val) and pd.notna(s_val):
                paper_t5_98[v] = (float(m_val), float(s_val))
    if not paper_t5_98:
        paper_t5_98 = fallback_t5_98

    audit_rows = []
    for col, (p_mean, p_sd) in paper_t5_98.items():
        if col not in df98.columns:
            continue
        s = df98[col].dropna()
        audit_rows.append(
            {
                "variable": col,
                "n_non_null": int(s.count()),
                "rep_mean": round(float(s.mean()), 4) if len(s) > 0 else np.nan,
                "paper_mean": p_mean,
                "rep_sd": round(float(s.std(ddof=1)), 4) if len(s) > 1 else np.nan,
                "paper_sd": p_sd,
            }
        )

    df_audit = pd.DataFrame(audit_rows)
    OUT_98_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df98.to_csv(OUT_98_PATH, index=False)
    df_audit.to_csv(AUDIT_PATH, index=False)

    print(f"Saved 98-country dataset: {OUT_98_PATH} ({df98.shape})")
    print(f"76-country subsample count (non-null i_priv_y): {df98['in_76_sample'].sum()}")
    print(f"GDP60 > $1,000 count: {df98['gt_1000_60'].sum()}")
    print("\n--- Table 5 Audit (98-country sample) ---")
    print(df_audit.to_string(index=False))


if __name__ == "__main__":
    main()