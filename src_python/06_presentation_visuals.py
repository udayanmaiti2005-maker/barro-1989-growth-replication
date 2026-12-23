from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_98_PATH = PROJECT_ROOT / "data_processed" / "barro_1989_sample_98.csv"
OUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "presentation"

PLAIN_LABELS = {
    "GR6085": "Annual Per-Capita GDP Growth (1960–1985)",
    "GDP60": "1960 Income per Person ($1,000s, 1980 prices)",
    "SEC60": "1960 Secondary School Enrollment Rate",
    "PRIM60": "1960 Primary School Enrollment Rate",
    "g_c_y": "Govt. Consumption / GDP (excl. Defense & Ed.)",
    "REV": "Revolutions & Coups per Year",
    "ASSASS": "Political Assassinations per Million / Year",
    "i_priv_y": "Private Investment Share of GDP (1970–1985)",
    "FERTNET_proxy": "Net Fertility Proxy (Surviving Births per Woman)",
    "AFRICA": "Sub-Saharan Africa",
    "LAT_AMER": "Latin America",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
})


def main() -> None:
    if not SAMPLE_98_PATH.exists():
        raise FileNotFoundError(f"Missing {SAMPLE_98_PATH}. Run Phase 2 first.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SAMPLE_98_PATH)

    # --- Visual 1: Two-panel Convergence Story ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=220)

    # Left: Unconditional
    v1 = df[["GDP60", "GR6085"]].dropna()
    r1 = v1["GDP60"].corr(v1["GR6085"])
    m1, b1 = np.polyfit(v1["GDP60"], v1["GR6085"], 1)
    xg1 = np.linspace(v1["GDP60"].min(), v1["GDP60"].max(), 100)
    axes[0].scatter(v1["GDP60"], v1["GR6085"] * 100, alpha=0.72, s=36, color="#64748B", edgecolors="white")
    axes[0].plot(xg1, (b1 + m1 * xg1) * 100, color="#0F172A", linewidth=2.2)
    axes[0].set_title("A. Without Controls: No Clear Convergence", loc="left")
    axes[0].set_xlabel(PLAIN_LABELS["GDP60"])
    axes[0].set_ylabel("Growth Rate (% per year)")
    axes[0].text(
        0.04, 0.94, f"Correlation r = {r1:.2f}\nPoor & rich countries look similar overall",
        transform=axes[0].transAxes, va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    # Right: Conditional partial residual on GDP60
    ctrl_cols = ["SEC60", "PRIM60", "g_c_y", "REV", "ASSASS"]
    v2 = df[["GR6085", "GDP60"] + ctrl_cols].dropna().copy()
    Z2 = sm.add_constant(v2[ctrl_cols])
    y_res = sm.OLS(v2["GR6085"], Z2).fit().resid
    x_res = sm.OLS(v2["GDP60"], Z2).fit().resid
    r2 = np.corrcoef(x_res, y_res)[0, 1]
    m2, b2 = np.polyfit(x_res, y_res, 1)
    xg2 = np.linspace(x_res.min(), x_res.max(), 100)
    axes[1].scatter(x_res, y_res * 100, alpha=0.75, s=36, color="#0284C7", edgecolors="white")
    axes[1].plot(xg2, (b2 + m2 * xg2) * 100, color="#B91C1C", linewidth=2.2)
    axes[1].set_title("B. Holding Education & Policy Fixed: Catch-Up Emerges", loc="left")
    axes[1].set_xlabel("1960 Income Net of Controls ($1,000s)")
    axes[1].set_ylabel("Growth Net of Controls (% pts/yr)")
    axes[1].text(
        0.04, 0.94, f"Partial r = {r2:.2f}\nLower starting income -> faster growth\nwhen schooling is held constant",
        transform=axes[1].transAxes, va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
    )

    fig.suptitle("Why Barro (1989) Finds Conditional Convergence Across Countries", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_DIR / "slide01_convergence_story.png")
    plt.close(fig)

    # --- Visual 2: Growth per 1-SD Move in Key Factors (Plain-English Bars) ---
    base_cols = ["GDP60", "SEC60", "PRIM60", "g_c_y", "REV", "ASSASS"]
    d_reg = df[["GR6085"] + base_cols].dropna().copy()
    X_reg = sm.add_constant(d_reg[base_cols])
    ols_res = sm.OLS(d_reg["GR6085"], X_reg).fit(cov_type="HC0")

    sd_labels = {
        "SEC60": "Higher 1960 Secondary Schooling (+1 SD)",
        "PRIM60": "Higher 1960 Primary Schooling (+1 SD)",
        "ASSASS": "More Political Assassinations (+1 SD)",
        "REV": "More Revolutions & Coups (+1 SD)",
        "g_c_y": "Higher Govt. Consumption Share (+1 SD)",
        "GDP60": "Higher Starting 1960 Income (+1 SD)",
    }
    impacts = []
    for col, label in sd_labels.items():
        # Percentage-point change in annual growth rate for a +1 SD increase in predictor
        pct_pts = float(ols_res.params[col] * d_reg[col].std(ddof=1) * 100.0)
        impacts.append((label, pct_pts))
    impacts.sort(key=lambda t: t[1])

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    labels_sorted = [t[0] for t in impacts]
    vals_sorted = [t[1] for t in impacts]
    colors_sorted = ["#16A34A" if v >= 0 else "#DC2626" for v in vals_sorted]

    ax.barh(labels_sorted, vals_sorted, color=colors_sorted, alpha=0.88, height=0.58)
    ax.axvline(0, color="#334155", linewidth=1.0)
    for idx, val in enumerate(vals_sorted):
        offset = 0.05 if val >= 0 else -0.05
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, idx, f"{val:+.2f} pp", va="center", ha=ha, fontsize=9.5, fontweight="bold")

    ax.set_title("Impact of a One-Standard-Deviation Increase on Annual GDP Growth", loc="left")
    ax.set_xlabel("Change in Annual Per-Capita Growth (percentage points, 1960–1985)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "slide02_growth_drivers_1sd.png")
    plt.close(fig)

    # --- Visual 3: Regional Growth Comparison (Africa, Latin America, Rest of Sample) ---
    df_reg_grp = df.copy()
    df_reg_grp["Region Group"] = np.where(
        df_reg_grp["AFRICA"] == 1,
        "Sub-Saharan Africa",
        np.where(df_reg_grp["LAT_AMER"] == 1, "Latin America", "Other Sample Countries"),
    )
    grp_summary = (
        df_reg_grp.groupby("Region Group", observed=False)[["GR6085", "SEC60", "PRIM60"]]
        .mean()
        .reindex(["Sub-Saharan Africa", "Latin America", "Other Sample Countries"])
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    axes[0].bar(grp_summary.index, grp_summary["GR6085"] * 100, color=["#D97706", "#7C3AED", "#0284C7"], width=0.55)
    axes[0].set_title("Average Annual Growth Rate (1960–1985)", loc="left")
    axes[0].set_ylabel("Growth Rate (% per year)")
    axes[0].tick_params(axis="x", rotation=15)

    x_idx = np.arange(len(grp_summary))
    w = 0.35
    axes[1].bar(x_idx - w / 2, grp_summary["PRIM60"] * 100, width=w, label="Primary Enrollment (1960)", color="#0F766E")
    axes[1].bar(x_idx + w / 2, grp_summary["SEC60"] * 100, width=w, label="Secondary Enrollment (1960)", color="#6366F1")
    axes[1].set_title("Starting 1960 School Enrollment Rates", loc="left")
    axes[1].set_ylabel("Enrollment Rate (%)")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(grp_summary.index, rotation=15)
    axes[1].legend(frameon=True, facecolor="white", fontsize=9)

    fig.suptitle("Regional Differences in Growth and Initial Human Capital", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_DIR / "slide03_regional_comparison.png")
    plt.close(fig)

    print(f"Saved presentation charts to: {OUT_DIR}")


if __name__ == "__main__":
    main()