from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_98_PATH = PROJECT_ROOT / "data_processed" / "barro_1989_sample_98.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

# Clean visual style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
})

def add_ols_line(ax, x: pd.Series, y: pd.Series, color: str = "#1E3A8A", label: str = "Linear fit") -> float:
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    r = float(valid["x"].corr(valid["y"]))
    slope, intercept = np.polyfit(valid["x"], valid["y"], 1)
    x_grid = np.linspace(valid["x"].min(), valid["x"].max(), 200)
    ax.plot(x_grid, intercept + slope * x_grid, color=color, linewidth=2.0, label=label)
    return r

def partial_residual_series(
    df: pd.DataFrame, y_col: str, target_cols: list, control_cols: list[str]
) -> tuple[pd.Series, pd.Series, float, float]:
    """Frisch-Waugh-Lovell partial regression for y_col on target_cols given control_cols."""
    is_weighted_list = (
        len(target_cols) > 1
        and isinstance(target_cols[0], tuple)
    )
    target_names = [col for col, _ in target_cols] if is_weighted_list else list(target_cols)

    needed = [y_col] + target_names + control_cols
    sub = df[needed].dropna().copy()

    if is_weighted_list:
        x_raw = sum(w * sub[col] for col, w in target_cols)
    else:
        x_raw = sub[target_names[0]]

    if len(control_cols) > 0:
        Z = sm.add_constant(sub[control_cols])
        y_res = sm.OLS(sub[y_col], Z).fit().resid
        x_res = sm.OLS(x_raw, Z).fit().resid
    else:
        y_res = sub[y_col] - sub[y_col].mean()
        x_res = x_raw - x_raw.mean()

    slope = float(np.dot(x_res, y_res) / np.dot(x_res, x_res))
    part_corr = float(np.corrcoef(x_res, y_res)[0, 1])
    return x_res, y_res, slope, part_corr

def save_scatter(
    df: pd.DataFrame,
    x: pd.Series,
    y: pd.Series,
    title: str,
    subtitle: str,
    xlabel: str,
    ylabel: str,
    out_name: str,
    paper_r: str | None = None,
    color: str = "#1D4ED8",
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    ax.scatter(valid["x"], valid["y"], alpha=0.72, s=34, color=color, edgecolors="white", linewidth=0.5, label="Countries")
    rep_r = add_ols_line(ax, valid["x"], valid["y"], color="#0F172A", label="OLS trend")

    note_txt = f"N = {len(valid)} | Replicated r = {rep_r:.2f}"
    if paper_r:
        note_txt += f"\nPaper r = {paper_r}"
    ax.text(
        0.03,
        0.96,
        note_txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    ax.set_title(title, loc="left", pad=22)
    fig.text(0.125, 0.90, subtitle, fontsize=9, color="#475569")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(FIG_DIR / out_name)
    plt.close(fig)


def main() -> None:
    if not SAMPLE_98_PATH.exists():
        raise FileNotFoundError(f"Missing processed file: {SAMPLE_98_PATH}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SAMPLE_98_PATH)

    # Composite human-capital indices from Barro (1989)
    hc_growth = 0.0305 * df["SEC60"] + 0.0250 * df["PRIM60"]
    hc_fert = 3.01 * df["SEC60"] + 1.56 * df["PRIM60"]
    hc_inv = 0.131 * df["SEC60"] + 0.079 * df["PRIM60"]

    # Figure 1: GR6085 vs GDP60 (unconditional)
    save_scatter(
        df, df["GDP60"], df["GR6085"],
        title="Figure 1: Per Capita GDP Growth vs. Initial GDP (1960–1985)",
        subtitle="Unconditional cross-country relationship (no convergence without holding human capital fixed)",
        xlabel="Initial Real Per Capita GDP, GDP60 ($1,000s, 1980 prices)",
        ylabel="Annualized Growth Rate, GR6085",
        out_name="fig01_gr6085_vs_gdp60.png",
        paper_r="0.09",
    )

    # Figure 2: Partial association between GR6085 and GDP60
    controls_base = ["SEC60", "PRIM60", "g_c_y", "REV", "ASSASS"]
    x_res2, y_res2, slope2, r2 = partial_residual_series(df, "GR6085", ["GDP60"], controls_base)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    ax.scatter(x_res2, y_res2, alpha=0.72, s=34, color="#B91C1C", edgecolors="white", linewidth=0.5)
    add_ols_line(ax, x_res2, y_res2, color="#111827", label="Partial slope")
    ax.text(
        0.03, 0.96,
        f"N = {len(x_res2)} | Partial r = {r2:.2f} (Paper: -0.74)\nPartial slope = {slope2:.4f} (Paper: -0.0075)",
        transform=ax.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FECACA"),
    )
    ax.set_title("Figure 2: Conditional Convergence — Partial Effect of GDP60 on Growth", loc="left", pad=22)
    fig.text(0.125, 0.90, "Residuals after controlling for SEC60, PRIM60, g_c/y, REV, ASSASS (PPI60DEV unavailable in panel)", fontsize=8.5, color="#475569")
    ax.set_xlabel("GDP60 Residual (net of other regressors)")
    ax.set_ylabel("GR6085 Residual (net of other regressors)")
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(FIG_DIR / "fig02_partial_gr6085_gdp60.png")
    plt.close(fig)

    # Figure 3: Partial association between GR6085 and School Enrollment composite
    x_res3, y_res3, slope3, r3 = partial_residual_series(
        df, "GR6085", [("SEC60", 0.0305), ("PRIM60", 0.0250)], ["GDP60", "g_c_y", "REV", "ASSASS"]
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    ax.scatter(x_res3, y_res3, alpha=0.72, s=34, color="#0F766E", edgecolors="white", linewidth=0.5)
    add_ols_line(ax, x_res3, y_res3, color="#111827", label="Partial slope")
    ax.text(
        0.03, 0.96,
        f"N = {len(x_res3)} | Partial r = {r3:.2f} (Paper: 0.73)\nPartial slope = {slope3:.2f} (Paper: ~1.00)",
        transform=ax.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#99F6E4"),
    )
    ax.set_title("Figure 3: Partial Effect of Initial School Enrollment on Growth", loc="left", pad=22)
    fig.text(0.125, 0.90, "HC index = 0.0305*SEC60 + 0.0250*PRIM60; controlling for GDP60, g_c/y, REV, ASSASS", fontsize=8.5, color="#475569")
    ax.set_xlabel("School Enrollment Index Residual")
    ax.set_ylabel("GR6085 Residual")
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(FIG_DIR / "fig03_partial_gr6085_schooling.png")
    plt.close(fig)

    # Figure 4: Simple GR6085 vs School Enrollment composite
    save_scatter(
        df, hc_growth, df["GR6085"],
        title="Figure 4: Growth vs. School Enrollment Composite (Unconditional)",
        subtitle="Simple bivariate relationship using 0.0305*SEC60 + 0.0250*PRIM60",
        xlabel="School Enrollment Index (0.0305*SEC60 + 0.0250*PRIM60)",
        ylabel="Annualized Growth Rate, GR6085",
        out_name="fig04_gr6085_vs_schooling.png",
        paper_r="0.43",
        color="#0F766E",
    )

    # Figures 5 & 6: Net Fertility proxy vs GDP60 and Schooling composite
    save_scatter(
        df, df["GDP60"], df["FERTNET_proxy"],
        title="Figure 5: Net Fertility Proxy vs. Initial GDP (GDP60)",
        subtitle="Uses infant-mortality proxy (FERTNET_proxy = FERT * (1 - MORT04_proxy))",
        xlabel="Initial Real Per Capita GDP, GDP60 ($1,000s)",
        ylabel="Net Fertility Proxy (births surviving infancy)",
        out_name="fig05_fertnet_vs_gdp60.png",
        paper_r="-0.74",
        color="#7C3AED",
    )
    save_scatter(
        df, hc_fert, df["FERTNET_proxy"],
        title="Figure 6: Net Fertility Proxy vs. School Enrollment Composite",
        subtitle="Human-capital weights: 3.01*SEC60 + 1.56*PRIM60",
        xlabel="School Enrollment Index (3.01*SEC60 + 1.56*PRIM60)",
        ylabel="Net Fertility Proxy (births surviving infancy)",
        out_name="fig06_fertnet_vs_schooling.png",
        paper_r="-0.87",
        color="#7C3AED",
    )

    # Figures 7 & 8: Private Investment ratio vs GDP60 and Schooling composite (76-country subsample)
    df76 = df[df["in_76_sample"] == 1].copy()
    hc_inv_76 = 0.131 * df76["SEC60"] + 0.079 * df76["PRIM60"]
    save_scatter(
        df76, df76["GDP60"], df76["i_priv_y"],
        title="Figure 7: Private Investment Share vs. Initial GDP (76-Country Sample)",
        subtitle="Average private investment-to-GDP ratio (1970–1985) vs. GDP60",
        xlabel="Initial Real Per Capita GDP, GDP60 ($1,000s)",
        ylabel="Private Investment / GDP (i_priv/y)",
        out_name="fig07_ipriv_vs_gdp60.png",
        paper_r="0.42",
        color="#D97706",
    )
    save_scatter(
        df76, hc_inv_76, df76["i_priv_y"],
        title="Figure 8: Private Investment Share vs. School Enrollment Composite",
        subtitle="76-country sample; human-capital weights: 0.131*SEC60 + 0.079*PRIM60",
        xlabel="School Enrollment Index (0.131*SEC60 + 0.079*PRIM60)",
        ylabel="Private Investment / GDP (i_priv/y)",
        out_name="fig08_ipriv_vs_schooling.png",
        paper_r="0.64",
        color="#D97706",
    )

    # Figure 9: Partial association between GR6085 and g_c/y
    x_res9, y_res9, slope9, r9 = partial_residual_series(
        df, "GR6085", ["g_c_y"], ["GDP60", "SEC60", "PRIM60", "REV", "ASSASS"]
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    ax.scatter(x_res9, y_res9, alpha=0.72, s=34, color="#1E40AF", edgecolors="white", linewidth=0.5)
    add_ols_line(ax, x_res9, y_res9, color="#111827", label="Partial slope")
    ax.text(
        0.03, 0.96,
        f"N = {len(x_res9)} | Partial r = {r9:.2f}\nPartial slope = {slope9:.3f} (Paper: -0.119)",
        transform=ax.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
    )
    ax.set_title("Figure 9: Partial Effect of Government Consumption (g_c/y) on Growth", loc="left", pad=22)
    fig.text(0.125, 0.90, "Controlling for GDP60, SEC60, PRIM60, REV, ASSASS (g_c/y excludes defense & education)", fontsize=8.5, color="#475569")
    ax.set_xlabel("g_c/y Residual (net of other regressors)")
    ax.set_ylabel("GR6085 Residual (net of other regressors)")
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    plt.savefig(FIG_DIR / "fig09_partial_gr6085_gcy.png")
    plt.close(fig)

    # Figures 10 & 11: Panel PPP price ratios (1985-base pWT v5.5 in ppp.prn) vs GDP60
    # Note: Paper Figures 10-11 use 1960 PPPY60 & PPPI60 (1980 base); ppp.prn provides pysh560 & pish560
    save_scatter(
        df, df["GDP60"], df["pysh560"],
        title="Figure 10 (Panel Proxy): GDP Price Level (pysh560) vs. GDP60",
        subtitle="Note: Panel contains pysh560 (PWT v5.5); Barro Fig. 10 plots 1960 PPPY60 (1980 base)",
        xlabel="Initial Real Per Capita GDP, GDP60 ($1,000s)",
        ylabel="GDP Price Level Index (pysh560)",
        out_name="fig10_pysh560_vs_gdp60.png",
        color="#475569",
    )
    save_scatter(
        df, df["GDP60"], df["pish560"],
        title="Figure 11 (Panel Proxy): Investment Price Level (pish560) vs. GDP60",
        subtitle="Note: Panel contains pish560 (PWT v5.5); Barro Fig. 11 plots 1960 PPPI60 (1980 base)",
        xlabel="Initial Real Per Capita GDP, GDP60 ($1,000s)",
        ylabel="Investment Price Level Index (pish560)",
        out_name="fig11_pish560_vs_gdp60.png",
        color="#475569",
    )

    print(f"Saved 11 figure PNGs to: {FIG_DIR}")


if __name__ == "__main__":
    main()