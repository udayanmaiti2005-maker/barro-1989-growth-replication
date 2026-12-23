from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REGS_PATH = PROJECT_ROOT / "outputs" / "replicated_regressions.csv"
CORR_PATH = PROJECT_ROOT / "outputs" / "residual_correlations.csv"
PUB_COEF_PATH = PROJECT_ROOT / "data_available" / "regression_coefficients.csv"
OUT_TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "fig12_coef_comparison_t1_m1.png"
REQ_PATH = PROJECT_ROOT / "requirements.txt"

# Standardize variable names between paper/extraction CSVs and our 04_replicate_tables.py output
TERM_MAP = {
    "const.": "const",
    "g_c/y": "g_c_y",
    "gC_y": "g_c_y",
    "i/y": "i_y",
    "i/y (70-85)": "i_y_7085",
    "i_priv/y": "i_priv_y",
    "ipriv_y": "i_priv_y",
    "g_i/y": "g_i_y",
    "gpub_y": "g_i_y",
    "g_i/i": "g_i_i",
    "gpub_i": "g_i_i",
    "LAT.AMER.": "LAT_AMER",
    "FERTNET": "FERTNET_proxy",
    "MORT04": "MORT04_proxy",
}


def build_fallback_published_df() -> pd.DataFrame:
    """Core published benchmarks (Tables 1-4 key models) if extraction CSV is not in data_available."""
    records = [
        ("Table 1", "(1)", "GDP60", -0.0075, 0.0012, 98, 0.56),
        ("Table 1", "(1)", "SEC60", 0.0305, 0.0079, 98, 0.56),
        ("Table 1", "(1)", "PRIM60", 0.0250, 0.0056, 98, 0.56),
        ("Table 1", "(1)", "g_c_y", -0.1190, 0.0280, 98, 0.56),
        ("Table 1", "(1)", "REV", -0.0195, 0.0063, 98, 0.56),
        ("Table 1", "(1)", "ASSASS", -0.0333, 0.0155, 98, 0.56),
        ("Table 1", "(2)", "GDP60", -0.0111, 0.0031, 98, 0.56),
        ("Table 1", "(2)", "GDP60SQ", 0.00051, 0.00038, 98, 0.56),
        ("Table 1", "(3)", "GDP60", -0.0089, 0.0016, 98, 0.49),
        ("Table 1", "(4)", "GDP60", -0.0071, 0.0048, 98, 0.50),
        ("Table 1", "(4)", "GDP70", -0.0015, 0.0037, 98, 0.50),
        ("Table 1", "(5)", "GDP60", -0.0065, 0.0010, 55, 0.63),
        ("Table 1", "(14)", "AFRICA", -0.0114, 0.0039, 98, 0.62),
        ("Table 1", "(14)", "LAT_AMER", -0.0129, 0.0030, 98, 0.62),
        ("Table 4", "(24)", "i_y", 0.0680, 0.0320, 98, 0.59),
        ("Table 4", "(25)", "i_y", 0.0640, 0.0320, 98, 0.62),
        ("Table 4", "(25)", "FERTNET_proxy", -0.0043, 0.0014, 98, 0.62),
        ("Table 4", "(29)", "AFRICA", -0.0104, 0.0035, 98, 0.66),
        ("Table 4", "(29)", "LAT_AMER", -0.0104, 0.0028, 98, 0.66),
    ]
    return pd.DataFrame(
        records,
        columns=["table", "model_id", "term", "pub_coef", "pub_se", "pub_n", "pub_r2"],
    )


def load_published_benchmarks() -> pd.DataFrame:
    if PUB_COEF_PATH.exists():
        raw = pd.read_csv(PUB_COEF_PATH)
        df_pub = pd.DataFrame({
            "table": raw["table"].astype(str).str.strip(),
            "model_id": "(" + raw["regression"].astype(str).str.strip() + ")",
            "term": raw["variable"].astype(str).str.strip().replace(TERM_MAP),
            "pub_coef": pd.to_numeric(raw["coefficient_published"], errors="coerce"),
            "pub_se": pd.to_numeric(raw["standard_error_published"], errors="coerce"),
            "pub_n": pd.to_numeric(raw["observations_published"], errors="coerce"),
            "pub_r2": pd.to_numeric(raw["r_squared_published"], errors="coerce"),
        })
        return df_pub.dropna(subset=["pub_coef"])
    return build_fallback_published_df()


def main() -> None:
    if not REGS_PATH.exists():
        raise FileNotFoundError(f"Missing replicated regressions file: {REGS_PATH}")

    OUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FIG_PATH.parent.mkdir(parents=True, exist_ok=True)

    df_rep = pd.read_csv(REGS_PATH).copy()
    df_rep["term_std"] = df_rep["term"].replace(TERM_MAP)
    df_pub = load_published_benchmarks()

    comp = df_rep.merge(
        df_pub,
        left_on=["table", "model_id", "term_std"],
        right_on=["table", "model_id", "term"],
        how="left",
        suffixes=("", "_pub"),
    )

    comp["coef_diff"] = comp["coef"] - comp["pub_coef"]
    comp["same_sign"] = np.where(
        comp["pub_coef"].notna(),
        np.sign(comp["coef"]) == np.sign(comp["pub_coef"]),
        np.nan,
    )

    out_cols = [
        "table", "model_id", "dep_var", "term_std",
        "coef", "pub_coef", "coef_diff", "same_sign",
        "se", "pub_se", "n_obs", "pub_n", "r2", "pub_r2", "notes",
    ]
    comp_out = comp[out_cols].rename(columns={"term_std": "term"})
    comp_path = OUT_TABLES_DIR / "comparison_replicated_vs_paper.csv"
    comp_out.to_csv(comp_path, index=False)

    # Summary scorecard across matched rows
    matched = comp_out[comp_out["pub_coef"].notna()].copy()
    sign_rate = float(matched["same_sign"].mean()) if len(matched) > 0 else np.nan
    mae_coef = float(matched["coef_diff"].abs().mean()) if len(matched) > 0 else np.nan

    scorecard = pd.DataFrame([{
        "total_replicated_rows": int(len(comp_out)),
        "matched_paper_rows": int(len(matched)),
        "same_sign_share": round(sign_rate, 4) if pd.notna(sign_rate) else np.nan,
        "mean_abs_coef_diff": round(mae_coef, 6) if pd.notna(mae_coef) else np.nan,
        "residual_corr_file_exists": bool(CORR_PATH.exists()),
    }])
    score_path = OUT_TABLES_DIR / "validation_scorecard.csv"
    scorecard.to_csv(score_path, index=False)

    # Visual comparison for Table 1 Model (1) core regressors (excluding scale-heavy g_c_y)
    t1_m1 = matched[
        (matched["table"] == "Table 1")
        & (matched["model_id"] == "(1)")
        & (matched["term"].isin(["GDP60", "SEC60", "PRIM60", "REV", "ASSASS"]))
    ].copy()

    if len(t1_m1) > 0:
        fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
        x_pos = np.arange(len(t1_m1))
        width = 0.36

        ax.bar(x_pos - width / 2, t1_m1["pub_coef"], width=width, label="Barro (1989) Published", color="#334155")
        ax.bar(x_pos + width / 2, t1_m1["coef"], width=width, label="Replicated (1994 Panel, HC0)", color="#0284C7")
        ax.axhline(0, color="#64748B", linewidth=0.9)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(t1_m1["term"])
        ax.set_ylabel("Estimated Coefficient")
        ax.set_title("Table 1, Model (1): Published vs. Replicated Coefficients", loc="left", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(frameon=True, facecolor="white")
        plt.tight_layout()
        plt.savefig(OUT_FIG_PATH)
        plt.close(fig)

    # Write requirements.txt for clean environment reproduction
    reqs = [
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "scipy>=1.11.0",
        "statsmodels>=0.14.0",
        "matplotlib>=3.8.0",
        "openpyxl>=3.1.0",
    ]
    REQ_PATH.write_text("\n".join(reqs) + "\n", encoding="utf-8")

    print(f"Saved comparison table: {comp_path} ({len(comp_out)} rows)")
    print(f"Saved validation scorecard: {score_path}")
    print(f"Saved chart: {OUT_FIG_PATH}")
    print(f"Saved requirements: {REQ_PATH}")
    print("\n--- Validation Scorecard ---")
    print(scorecard.to_string(index=False))
    print("\n--- Sample Comparison (Table 1 Model 1) ---")
    print(
        comp_out[(comp_out["table"] == "Table 1") & (comp_out["model_id"] == "(1)")][
            ["term", "coef", "pub_coef", "coef_diff", "same_sign", "se", "pub_se"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()