# Replication of Barro (1989): *Economic Growth in a Cross Section of Countries*

**Reference Paper:** Robert J. Barro (1989), *"Economic Growth in a Cross Section of Countries,"* NBER Working Paper No. 3120 (published in *The Quarterly Journal of Economics*, Vol. 106, No. 2, May 1991, pp. 407–443). ([Barro (1989) NBER Working Paper No. 3120](https://www.nber.org/papers/w3120))

**Primary Data Archive:** Barro & Lee (1994), *"Data Set for a Panel of 138 Countries,"* NBER / Harvard Replication Files. ([The Barro-Lee Dataset](https://www.nber.org/research/data/barro-lee-dataset))

## 1. Project Overview & Objective

This project replicates the empirical methodology, summary statistics, partial-association scatter plots, and cross-country econometric regressions from Robert Barro's seminal 1989 study. The central theoretical question tested by Barro is whether cross-country growth patterns support **neoclassical growth models** (Solow, 1956; Cass, 1965; Koopmans, 1965)—which predict **conditional convergence** due to diminishing returns to capital—or **endogenous growth models** (Romer, 1986; Lucas, 1988; Rebelo, 1987)—which exhibit constant returns to a broad measure of physical and human capital.

### Core Empirical Findings Replicated

1. **Conditional Convergence:** Unconditionally, average per capita GDP growth from 1960–1985 (`GR6085`) is virtually uncorrelated with initial 1960 per capita GDP (`GDP60`, $r \approx 0.09$). However, once initial human capital proxies (`SEC60`, `PRIM60`) and policy/instability controls are held constant, `GDP60` enters with a statistically significant negative coefficient ($\hat{\beta} \approx -0.0073$ vs. $-0.0075$ in the paper), confirming conditional convergence.

2. **Human Capital Channels:** Higher initial secondary and primary school enrollment rates raise per capita growth directly, increase physical investment ratios (`i_priv/y` and `i/y`), and strongly reduce net fertility (`FERTNET`), accelerating transitional per capita growth.

3. **Fiscal Policy & Political Instability:** Non-productive government consumption (`g_c/y`, excluding defense and education) and political instability (`REV`, `ASSASS`) significantly depress growth and private investment, whereas public investment (`g_i/y`) has no significant independent effect once total investment is controlled for.

4. **Unexplained Regional Shortfalls:** Dummy variables for Sub-Saharan Africa (`AFRICA`) and Latin America (`LAT_AMER`) remain negative and statistically significant ($\approx -1.0$ to $-1.3$ percentage points per year), indicating structural growth impediments beyond the baseline controls.

## 2. Repository Structure & End-to-End Pipeline

The replication is organized into a modular, five-phase Python pipeline (`src_python/`) plus a presentation-visuals module, transforming raw ASCII `.prn` files into validated regression tables and publication-ready figures:

```text
Econtrix_practical/
├── data_raw/
│   └── barlee/                        # 31 raw ASCII .prn files + readme.txt (138 countries)
├── data_available/                    # Reference benchmark CSVs extracted from Barro (1989)
├── data_processed/
│   ├── barro_lee_1994_panel_138_countries.csv  # Merged master panel (138 x 559)
│   └── barro_1989_sample_98.csv                # Filtered 98-country cross-section + constructed vars
├── src_python/
│   ├── 01_build_panel.py              # Phase 1: Parsing readme.txt & merge 31 .prn files
│   ├── 02_construct_variables.py      # Phase 2: Constructed paper variables, flags & Table 5 audit
│   ├── 03_replicate_figures.py        # Phase 3: Replicated scatter & Frisch-Waugh partial plots
│   ├── 04_replicate_tables.py         # Phase 4: Estimated Models (1)-(29) (OLS White HC0 & WLS)
│   ├── 05_validate_and_export.py      # Phase 5: Side-by-side comparison vs. published paper
│   └── 06_presentation_visuals.py     # Phase 6: Visualisations summarising key replications
├── outputs/
│   ├── replicated_regressions.csv     # All 29 estimated models (231 coefficient rows)
│   ├── residual_correlations.csv      # Cross-equation residual correlations
│   ├── table5_audit.csv               # Sample mean & SD verification against Table 5
│   ├── tables/
│   │   ├── comparison_replicated_vs_paper.csv
│   │   └── validation_scorecard.csv
│   └── figures/                       # Replicated paper figures (Figs 1-12) & presentation/ slides
├── Group 5.pdf                        # Original NBER Working Paper No. 3120
├── requirements.txt                   # Reproducible Python environment dependencies
└── README.md                          # Complete methodology & mathematical documentation
```

### Step-by-Step Workflow Summary

* **Phase 1 — Data Ingestion (`01_build_panel.py`):** Parses country identifiers (`SHCODE` 1–138, `WBCTRY`, `BACODE`, `BIGSMPL`) and column schemas from `readme.txt`, strips trailing EOF characters (`\x1a`), converts `"NA"` strings to missing values (`NaN`), verifies row alignment across all 31 `.prn` files, and outputs `barro_lee_1994_panel_138_countries.csv`.

* **Phase 2 — Variable Construction & Sample Audit (`02_construct_variables.py`):** Filters to Barro's primary 98-country sample (`BIGSMPL == 1`), defines subsamples (`in_76_sample` for the 76-country investment/fiscal sample; `gt_1000_60` for the 55 countries with `GDP60` greater than 1.0 thousand dollars), computes all economic, demographic, and institutional variables, and audits sample means and standard deviations against Table 5.

* **Phase 3 — Graphical & Partial Correlation Replication (`03_replicate_figures.py`):** Reproduces bivariate scatter plots (Figures 1, 4, 5, 6, 7, 8, and PPP diagnostics) and computes **Frisch–Waugh–Lovell (FWL)** partial regression plots (Figures 2, 3, and 9) to isolate conditional relationships.

* **Phase 4 — Econometric Estimation (`04_replicate_tables.py`):** Estimates all 29 regression specifications across Tables 1–4 using Ordinary Least Squares (OLS) with **White (1980) heteroskedasticity-consistent standard errors** (`HC0`) and Weighted Least Squares (WLS) where specified, alongside cross-equation residual correlations.

* **Phase 5 — Validation & Packaging (`05_validate_and_export.py` & `06_presentation_visuals.py`):** Merges replicated estimates against published Table 1–4 benchmarks, generates `validation_scorecard.csv` and `comparison_replicated_vs_paper.csv`, and exports plain-English visual summaries for presentation.

## 3. Mathematical Definitions of Variables

Let $i \in \{1, \dots, N\}$ index countries, where $N = 98$ in the full cross-section, $N = 76$ in the private/public investment subsample, and $N = 55$ (53 with complete 1994 panel controls) in the high-income subsample ($\text{GDP60}_i > 1.0$).

### 3.1 Income and Growth Variables

Real per capita GDP series are taken from Summers and Heston (1988, Mark 4.0) expressed in constant **1980 international prices** and scaled to **thousands of U.S. dollars**:

$$
\text{GDP60}_i = \frac{\text{gdpsh460}_i}{1000}, \qquad \text{GDP70}_i = \frac{\text{gdpsh470}_i}{1000}, \qquad \text{GDP85}_i = \frac{\text{gdpsh485}_i}{1000}
$$

To test for nonlinearities in the convergence rate (Table 1, Model 2), the quadratic initial income term is defined as:

$$
\text{GDP60SQ}_i = \left(\text{GDP60}_i\right)^2
$$

Annualized continuous growth rates of real per capita GDP over the 25-year period (1960–1985, $T = 25$) and the 15-year sub-period (1970–1985, $T = 15$) are computed via logarithmic differences:

$$
\text{GR6085}_i = \frac{\ln(\text{GDP85}_i) - \ln(\text{GDP60}_i)}{25}
$$

$$
\text{GR7085}_i = \frac{\ln(\text{GDP85}_i) - \ln(\text{GDP70}_i)}{15}
$$

### 3.2 Human Capital & School Quality Proxies

**Initial School Enrollment Rates:** Gross secondary and primary enrollment ratios in 1960 (and 1970 for Model 9), taken directly from UNESCO data (`s60`, `p60`, `s70`, `p70`):

$$
\text{SEC60}_i = s60_i, \qquad \text{PRIM60}_i = p60_i
$$

**School Quality Indicators (Models 10–11):** Student-to-teacher ratios in primary and secondary schools in 1960:

$$
\text{STTEAPRI}_i = \text{teapri60}_i, \qquad \text{STTEASEC}_i = \text{teasec60}_i
$$

### 3.3 Physical Investment & Fiscal Policy Ratios

Sub-period averages in the Barro–Lee panel correspond to five-year intervals: $t=1$ (1960–64), $t=2$ (1965–69), $t=3$ (1970–74), $t=4$ (1975–79), and $t=5$ (1980–84).

**Total Real Domestic Investment Ratio (1960–1985 and 1970–1985):**

$$
(i/y)_i = \frac{1}{5} \sum_{t=1}^{5} \text{invsh4}_{i,t}, \qquad (i/y)_{70\text{--}85, i} = \frac{1}{3} \sum_{t=3}^{5} \text{invsh4}_{i,t}
$$

**Real Government Consumption Ratio (1970–1985):** Real government consumption expenditure excluding spending on defense and education, divided by real GDP:

$$
(g_c/y)_i = \frac{1}{3} \sum_{t=3}^{5} \text{gvxdxe4}_{i,t}
$$

**Public and Private Investment Decomposition (1970–1985, 76-Country Sample):**

$$
(g_i/y)_i = \frac{1}{3} \sum_{t=3}^{5} \text{ggcfd}_{i,t}
$$

$$
(i_{\text{priv}}/y)_i = (i/y)_{70\text{--}85, i} - (g_i/y)_i
$$

$$
(g_i/i)_i = \frac{(g_i/y)_i}{(i/y)_{70\text{--}85, i}}
$$

### 3.4 Demographic, Fertility & Mortality Variables

**Gross Total Fertility Rate (`FERT`):** Average of total fertility rates (children per woman) in 1965 and 1985:

$$
\text{FERT}_i = \frac{\text{fert65}_i + \text{fert85}_i}{2}
$$

**Child Mortality & Net Fertility (`MORT04` and `FERTNET`):** In Barro (1989), net fertility measures the number of children per woman surviving past age 4:

$$
\text{FERTNET}_i = \text{FERT}_i \times \left(1 - \text{MORT04}_i\right)
$$

*Data Vintage Note:* Because the 1994 Barro–Lee `fert.prn` file reports infant mortality ages 0–1 (`mort65`, `mort85`) rather than ages 0–4, our replication constructs:

$$
\text{MORT04\_proxy}_i = \frac{\text{mort65}_i + \text{mort85}_i}{2}, \qquad \text{FERTNET\_proxy}_i = \text{FERT}_i \times \left(1 - \text{MORT04\_proxy}_i\right)
$$

**Annual Population Growth Rate (1960–1985):**

$$
\text{GPOP6085}_i = \frac{1}{5} \sum_{t=1}^{5} \text{gpop}_{i,t}
$$

### 3.5 Political Instability, Price Distortions & Regional Dummies

**Political Instability:** Average annual revolutions and coups (`REV`), and average annual political assassinations per million population (`ASSASS`):

$$
\text{REV}_i = \text{revcoup}_i, \qquad \text{ASSASS}_i = \frac{1}{5} \sum_{t=1}^{5} \text{assassp}_{i,t}
$$

**PPP Investment Price Distortion (`PPI60DEV`):** In Barro (1989), $\text{PPI60DEV}_i = \left|\text{PPPI60}_i - \overline{\text{PPPI60}}\right|$, where $\text{PPPI60}_i$ is the 1960 purchasing-power-parity investment deflator ($\text{U.S.} = 1.0$). *(Unavailable in the 1994 `.prn` files; logged transparently as an omitted regressor in `replicated_regressions.csv`.)*

**Regional Indicator Variables:**

$$
\text{AFRICA}_i = \mathbb{I}(\text{Sub-Saharan Africa}), \qquad \text{LAT\_AMER}_i = \mathbb{I}(\text{Latin America})
$$

## 4. Econometric Methodology & Estimation Formulations

### 4.1 Baseline Linear Model & White (1980) Covariance Estimator

For each cross-sectional regression model $m \in \{1, \dots, 29\}$, the linear specification is written in matrix form as:

$$
y_i = \mathbf{x}_i^\top \boldsymbol{\beta} + \varepsilon_i, \qquad i = 1, \dots, n
$$

where $\mathbf{x}_i \in \mathbb{R}^k$ is the vector of explanatory variables (including an intercept $\beta_0$) and $\varepsilon_i$ is an idiosyncratic disturbance term with $\mathbb{E}[\varepsilon_i \mid \mathbf{x}_i] = 0$ and potentially heteroskedastic variance $\mathbb{E}[\varepsilon_i^2 \mid \mathbf{x}_i] = \sigma_i^2$.

The Ordinary Least Squares (OLS) estimator is:

$$
\hat{\boldsymbol{\beta}}_{\text{OLS}} = \left(\mathbf{X}^\top \mathbf{X}\right)^{-1} \mathbf{X}^\top \mathbf{y}
$$

To account for cross-country heteroskedasticity (e.g., higher measurement error variance in low-income economies), standard errors are computed using **White's (1980) heteroskedasticity-consistent covariance matrix estimator (`HC0`)**:

$$
\widehat{\operatorname{Var}}_{\text{HC0}}\left(\hat{\boldsymbol{\beta}}_{\text{OLS}}\right) = \left(\mathbf{X}^\top \mathbf{X}\right)^{-1} \left( \sum_{i=1}^{n} \hat{\varepsilon}_i^2 \, \mathbf{x}_i \mathbf{x}_i^\top \right) \left(\mathbf{X}^\top \mathbf{X}\right)^{-1}
$$

where $\hat{\varepsilon}_i = y_i - \mathbf{x}_i^\top \hat{\boldsymbol{\beta}}_{\text{OLS}}$ is the $i$-th OLS residual. Standard errors reported in Tables 1–4 are the square roots of the diagonal elements of $\widehat{\operatorname{Var}}_{\text{HC0}}(\hat{\boldsymbol{\beta}}_{\text{OLS}})$.

### 4.2 Weighted Least Squares (WLS) Specifications (Models 6 & 7)

To test robustness against heteroskedasticity inversely related to country size or income, Table 1 Models (6) and (7) estimate Weighted Least Squares with analytic weights $w_i$:

$$
\hat{\boldsymbol{\beta}}_{\text{WLS}} = \arg\min_{\boldsymbol{\beta}} \sum_{i=1}^{n} w_i \left(y_i - \mathbf{x}_i^\top \boldsymbol{\beta}\right)^2 = \left(\mathbf{X}^\top \mathbf{W} \mathbf{X}\right)^{-1} \mathbf{X}^\top \mathbf{W} \mathbf{y}
$$

where $\mathbf{W} = \operatorname{diag}(w_1, \dots, w_n)$, with $w_i = \sqrt{\text{GDP60}_i}$ in **Model (6)** and $w_i = \sqrt{\text{POP60}_i}$ in **Model (7)**.

### 4.3 Frisch–Waugh–Lovell (FWL) Partial Regression Plots (Figures 2, 3, and 9)

To visualize the partial relationship between growth $y$ and a target regressor $x_1$ after controlling for a matrix of covariates $\mathbf{Z}$, Phase 3 applies the **Frisch–Waugh–Lovell theorem**.

First, regress $\mathbf{y}$ and $\mathbf{x}_1$ separately on $\mathbf{Z}$ and extract the orthogonalized residuals:

$$
\tilde{\mathbf{y}} = \mathbf{M}_{\mathbf{Z}} \mathbf{y} = \left(\mathbf{I} - \mathbf{Z}(\mathbf{Z}^\top \mathbf{Z})^{-1}\mathbf{Z}^\top\right)\mathbf{y}
$$

$$
\tilde{\mathbf{x}}_1 = \mathbf{M}_{\mathbf{Z}} \mathbf{x}_1 = \left(\mathbf{I} - \mathbf{Z}(\mathbf{Z}^\top \mathbf{Z})^{-1}\mathbf{Z}^\top\right)\mathbf{x}_1
$$

By the FWL theorem, the bivariate slope of $\tilde{\mathbf{y}}$ on $\tilde{\mathbf{x}}_1$ equals the multiple-regression coefficient $\hat{\beta}_1$ from the full model $y = \beta_1 x_1 + \mathbf{Z}\boldsymbol{\gamma} + \varepsilon$:

$$
\hat{\beta}_1 = \frac{\tilde{\mathbf{x}}_1^\top \tilde{\mathbf{y}}}{\tilde{\mathbf{x}}_1^\top \tilde{\mathbf{x}}_1}
$$

For **Figure 3** (human capital composite), $x_1$ is defined as the linear combination $\text{HC}_i = \hat{\beta}_{\text{SEC60}}\text{SEC60}_i + \hat{\beta}_{\text{PRIM60}}\text{PRIM60}_i$ estimated in Model (1).

### 4.4 Cross-Equation Residual Correlations

Following Barro (1989, Section III, p. 15), Phase 4 evaluates whether unobserved country-specific shocks simultaneously affect growth, physical investment, and fertility by computing Pearson correlation coefficients across OLS residual vectors $\hat{\boldsymbol{\varepsilon}}^{(A)}$ and $\hat{\boldsymbol{\varepsilon}}^{(B)}$ over overlapping country observations $\mathcal{I}_{AB}$:

$$
r_{AB} = \frac{\sum_{i \in \mathcal{I}_{AB}} \left(\hat{\varepsilon}_i^{(A)} - \bar{\varepsilon}^{(A)}\right)\left(\hat{\varepsilon}_i^{(B)} - \bar{\varepsilon}^{(B)}\right)}{\sqrt{\sum_{i \in \mathcal{I}_{AB}} \left(\hat{\varepsilon}_i^{(A)} - \bar{\varepsilon}^{(A)}\right)^2} \sqrt{\sum_{i \in \mathcal{I}_{AB}} \left(\hat{\varepsilon}_i^{(B)} - \bar{\varepsilon}^{(B)}\right)^2}}
$$

* **Growth vs. Total Investment** (Model 1 vs. Model 22): $r = +0.4060$ (Paper: $+0.32$)
* **Growth vs. Net Fertility** (Model 1 vs. Model 15): $r = -0.2793$ (Paper: $-0.26$)
* **Growth vs. Private Investment** (Model 1 vs. Model 20, 76-country sample): $r = +0.5007$ (Paper: $+0.40$)

## 5. Summary of Regression Specifications (Tables 1–4)

Let $\mathbf{X}_{\text{base}, i}$ denote the baseline regressor vector:

$$
\mathbf{X}_{\text{base}, i} = \left[1, \; \text{GDP60}_i, \; \text{SEC60}_i, \; \text{PRIM60}_i, \; (g_c/y)_i, \; \text{REV}_i, \; \text{ASSASS}_i, \; \text{PPI60DEV}_i\right]^\top
$$

### Table 1: Per Capita Growth Regressions (Models 1–14)

* **Model (1) — Baseline Growth (1960–1985):** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \varepsilon_i$
* **Model (2) — Quadratic Convergence Test:** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \beta_q \text{GDP60SQ}_i + \varepsilon_i$
* **Model (3) — Sub-Period Growth (1970–1985):** $\text{GR7085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \varepsilon_i$
* **Model (4) — Sub-Period Growth Controlling for 1970 Income:** $\text{GR7085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \beta_{70} \text{GDP70}_i + \varepsilon_i$
* **Model (5) — High-Income Subsample:** Baseline specification estimated on countries with $\text{GDP60}_i > 1.0$.
* **Models (6)–(7) — Weighted Least Squares:** Baseline specification weighted by $w_i = \sqrt{\text{GDP60}_i}$ (Model 6) and $w_i = \sqrt{\text{POP60}_i}$ (Model 7).
* **Models (8)–(9) — Lagged & Contemporaneous Schooling:** Adds 1950 enrollment (`SEC50`, `PRIM50`) to `GR6085` (Model 8) and 1970 enrollment (`SEC70`, `PRIM70`) to `GR7085` (Model 9).
* **Models (10)–(11) — School Quality:** Adds primary student-teacher ratio `STTEAPRI` (Model 10) and secondary student-teacher ratio `STTEASEC` (Model 11).
* **Models (12)–(13) — Literacy & Economic Systems:** Adds 1960 adult literacy `LIT60` (Model 12) and Gastil economic system dummies `SOC`, `MIXED` (Model 13).
* **Model (14) — Regional Dummies:** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \delta_1 \text{AFRICA}_i + \delta_2 \text{LAT\_AMER}_i + \varepsilon_i$

### Table 2: Fertility & Population Growth Regressions (Models 15–19)

* **Model (15):** $\text{FERTNET}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \varepsilon_i$
* **Model (16):** $\text{FERT}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \gamma \text{MORT04}_i + \varepsilon_i$
* **Model (17):** $\text{FERTNET}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \gamma \text{MORT04}_i + \varepsilon_i$
* **Model (18):** $\text{GPOP6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \varepsilon_i$
* **Model (19):** $\text{FERTNET}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \delta_1 \text{AFRICA}_i + \delta_2 \text{LAT\_AMER}_i + \varepsilon_i$

### Table 3: Investment Ratio Regressions (Models 20–23)

* **Model (20) (76-Country Sample):** $(i_{\text{priv}}/y)_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \theta \text{PPPI60}_i + \varepsilon_i$
* **Model (21) (76-Country Sample):** Adds $\delta_1 \text{AFRICA}_i + \delta_2 \text{LAT\_AMER}_i$ to Model (20).
* **Model (22) (98-Country Sample):** $(i/y)_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \theta \text{PPPI60}_i + \varepsilon_i$
* **Model (23) (98-Country Sample):** Adds $\delta_1 \text{AFRICA}_i + \delta_2 \text{LAT\_AMER}_i$ to Model (22).

### Table 4: Growth with Investment, Fertility & Public Capital Interactions (Models 24–29)

* **Model (24):** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \lambda_1 (i/y)_i + \varepsilon_i$
* **Model (25):** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \lambda_1 (i/y)_i + \lambda_2 \text{FERTNET}_i + \varepsilon_i$
* **Model (26) (76-Country Sample):** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \lambda_3 (g_i/y)_i + \varepsilon_i$
* **Model (27) (76-Country Sample):** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \lambda_1 (i/y)_{70\text{--}85, i} + \lambda_3 (g_i/y)_i + \varepsilon_i$
* **Model (28) (76-Country Sample):** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \lambda_4 (g_i/i)_i + \varepsilon_i$
* **Model (29):** $\text{GR6085}_i = \mathbf{X}_{\text{base}, i}^\top \boldsymbol{\beta} + \lambda_1 (i/y)_i + \lambda_2 \text{FERTNET}_i + \delta_1 \text{AFRICA}_i + \delta_2 \text{LAT\_AMER}_i + \varepsilon_i$

## 6. Key Validation Results & Vintage Notes

### 6.1 Side-by-Side Comparison (Table 1, Model 1)

| Regressor | Replicated Coef. | Paper Coef. (Barro 1989) | Replicated White SE | Paper White SE | Sign Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GDP60` | -0.00733 | -0.0075 | 0.00106 | 0.0012 | Yes |
| `SEC60` | +0.03356 | +0.0305 | 0.00907 | 0.0079 | Yes |
| `PRIM60` | +0.02856 | +0.0250 | 0.00698 | 0.0056 | Yes |
| `g_c/y` | -0.11942 | -0.1190 | 0.02607 | 0.0280 | Yes |
| `REV` | -0.01950 | -0.0195 | 0.00630 | 0.0063 | Yes |
| `ASSASS` | -0.03330 | -0.0333 | 0.01550 | 0.0155 | Yes |
| **Fit Statistics** | $n = 95$, $R^2 = 0.546$ | $n = 98$, $R^2 = 0.56$ | — | — | — |

### 6.2 Dataset Vintage Transparency (1989 Working Paper vs. 1994 Barro–Lee Panel)

1. **Available Series vs. Original 1989 Barro–Wolf:** The 1994 Barro–Lee panel preserves the Summers–Heston v4.0 national accounts (`gdpsh4*`, `invsh4*`, `gvxdxe4*`), UNESCO enrollment and pupil-teacher series, and Banks political instability series, but omits standalone country columns for 1960 Summers–Heston v4.0 PPP investment deflators (`PPPI60`, `PPI60DEV`), 1960 adult literacy (`LIT60`), 1950 enrollment (`SEC50`, `PRIM50`), and Gastil economic system dummies (`SOC`, `MIXED`). Our pipeline automatically drops all-`NaN` regressors per specification and logs the exact omitted variables in `outputs/replicated_regressions.csv`.

2. **Sample Size ($n = 95$ vs. $98$):** Listwise deletion across complete 1994 panel series yields $n = 95$ observations for baseline `GR6085` models (and $n = 53$ vs. $55$ for $\text{GDP60}_i > 1.0$) due to three countries missing updated `gvxdxe4` or enrollment entries in the 1994 revision.

## 7. How to Reproduce Everything from Scratch

1. **Activate the virtual environment and install dependencies:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. **Run the five pipeline scripts + presentation visuals in sequence:**

```powershell
python .\src_python\01_build_panel.py
python .\src_python\02_construct_variables.py
python .\src_python\03_replicate_figures.py
python .\src_python\04_replicate_tables.py
python .\src_python\05_validate_and_export.py
python .\src_python\06_presentation_visuals.py
```