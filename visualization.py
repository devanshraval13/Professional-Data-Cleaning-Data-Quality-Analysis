"""
visualization.py — Professional chart suite for data quality analysis.
All figures saved to images/ and returned for notebook embedding.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import missingno as msno
from scipy import stats
from typing import Optional

warnings.filterwarnings("ignore")

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(IMG_DIR, exist_ok=True)

# ── Palette & style ───────────────────────────────────────────────────────────
PALETTE = {
    "primary": "#2563EB",
    "secondary": "#7C3AED",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
    "muted": "#6B7280",
    "bg": "#F8FAFC",
    "bg2": "#1E293B",
}

def _apply_style():
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    })

def _save(fig, name: str) -> str:
    path = os.path.join(IMG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 1. MISSING VALUE MATRIX + BAR
# ─────────────────────────────────────────────────────────────────────────────

def plot_missing_overview(df: pd.DataFrame, title: str = "Missing Values") -> str:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"{title} — Overview", fontsize=15, fontweight="bold", y=1.01)

    # Matrix
    msno.matrix(df, ax=axes[0], sparkline=False, color=(0.15, 0.39, 0.92))
    axes[0].set_title("Missing Value Pattern Matrix", pad=12)

    # Bar
    mv = df.isna().mean().sort_values(ascending=False) * 100
    mv = mv[mv > 0]
    if mv.empty:
        axes[1].text(0.5, 0.5, "No missing values!", ha="center", va="center",
                     fontsize=14, color=PALETTE["success"])
        axes[1].set_title("Missing Value % per Column")
    else:
        colors = [PALETTE["danger"] if v > 30 else PALETTE["warning"] if v > 10
                  else PALETTE["primary"] for v in mv.values]
        axes[1].barh(mv.index, mv.values, color=colors, edgecolor="white", linewidth=0.5)
        for i, v in enumerate(mv.values):
            axes[1].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
        axes[1].set_xlabel("Missing %")
        axes[1].set_title("Missing Value % per Column", pad=12)
        axes[1].axvline(30, color=PALETTE["danger"], linestyle="--", linewidth=1, label="30% threshold")
        axes[1].legend()

    fig.tight_layout()
    return _save(fig, f"missing_overview_{'before' if 'raw' in title.lower() else 'after'}.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    _apply_style()
    num_df = df.select_dtypes(include=[np.number]).dropna()
    if num_df.shape[1] < 2:
        return ""
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", ax=ax,
                cmap="RdBu_r", center=0, linewidths=0.5,
                annot_kws={"size": 9},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap — Numeric Features", pad=15)
    fig.tight_layout()
    return _save(fig, "correlation_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. DISTRIBUTION GRID
# ─────────────────────────────────────────────────────────────────────────────

def plot_distributions(df: pd.DataFrame) -> str:
    _apply_style()
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if df[c].nunique() > 5][:6]
    if not num_cols:
        return ""

    ncols = 3
    nrows = (len(num_cols) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
    axes = np.array(axes).flatten()

    for i, col in enumerate(num_cols):
        data = pd.to_numeric(df[col], errors='coerce').dropna().astype(float)
        axes[i].hist(data, bins=30, color=PALETTE["primary"], edgecolor="white",
                     linewidth=0.5, alpha=0.85, density=True)
        # KDE overlay
        try:
            kde = stats.gaussian_kde(data)
            x = np.linspace(data.min(), data.max(), 200)
            axes[i].plot(x, kde(x), color=PALETTE["secondary"], linewidth=2)
        except Exception:
            pass
        axes[i].axvline(float(data.mean()), color=PALETTE["danger"], linestyle="--",
                        linewidth=1.5, label=f"Mean: {float(data.mean()):.1f}")
        axes[i].axvline(float(data.median()), color=PALETTE["warning"], linestyle=":",
                        linewidth=1.5, label=f"Median: {float(data.median()):.1f}")
        axes[i].set_title(col.replace("_", " ").title())
        axes[i].legend(fontsize=7)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Numeric Feature Distributions", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "distributions.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. OUTLIER BOXPLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_outlier_boxplots(raw: pd.DataFrame, clean: pd.DataFrame,
                           cols: Optional[list[str]] = None) -> str:
    _apply_style()
    if cols is None:
        cols = [c for c in ["salary", "age", "years_experience", "satisfaction_score"]
                if c in raw.columns]
    if not cols:
        return ""

    fig, axes = plt.subplots(2, len(cols), figsize=(4 * len(cols), 8))
    if len(cols) == 1:
        axes = axes.reshape(2, 1)

    for j, col in enumerate(cols):
        for row, (df_, label, color) in enumerate([
            (raw, "Before", PALETTE["warning"]),
            (clean, "After", PALETTE["success"]),
        ]):
            if col not in df_.columns:
                continue
            data = pd.to_numeric(df_[col], errors="coerce").dropna().astype(float)
            bp = axes[row, j].boxplot(data, patch_artist=True,
                                       medianprops={"color": "white", "linewidth": 2})
            for patch in bp["boxes"]:
                patch.set_facecolor(color)
            axes[row, j].set_title(f"{col.replace('_',' ').title()} — {label}")
            axes[row, j].set_xlabel("")

    fig.suptitle("Outlier Comparison: Before vs After Cleaning", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "outlier_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. CATEGORY COUNTPLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_categories(df: pd.DataFrame) -> str:
    _apply_style()
    cat_cols = [c for c in ["gender", "department", "country", "performance_rating"]
                if c in df.columns]
    if not cat_cols:
        return ""

    ncols = 2
    nrows = (len(cat_cols) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5 * nrows))
    axes = np.array(axes).flatten()

    colors = [PALETTE["primary"], PALETTE["secondary"],
              PALETTE["success"], PALETTE["warning"]]
    for i, col in enumerate(cat_cols):
        vc = df[col].value_counts(dropna=False).head(10)
        axes[i].bar(range(len(vc)), vc.values, color=colors[i % len(colors)],
                    edgecolor="white", linewidth=0.5)
        axes[i].set_xticks(range(len(vc)))
        axes[i].set_xticklabels(vc.index.astype(str), rotation=35, ha="right")
        axes[i].set_title(col.replace("_", " ").title())
        axes[i].set_ylabel("Count")
        for j, v in enumerate(vc.values):
            axes[i].text(j, v + 0.5, str(v), ha="center", fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Categorical Feature Distributions (After Cleaning)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "category_distributions.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. BEFORE vs AFTER QUALITY DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

def plot_quality_dashboard(before_scores: dict, after_scores: dict) -> str:
    _apply_style()
    dims = ["completeness", "uniqueness", "validity", "consistency", "timeliness"]
    before_vals = [before_scores.get(d, 0) for d in dims]
    after_vals = [after_scores.get(d, 0) for d in dims]

    fig = plt.figure(figsize=(16, 10), facecolor=PALETTE["bg"])
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Radar chart (polar)
    ax_radar = fig.add_subplot(gs[0, 0], polar=True)
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]
    b_vals = before_vals + [before_vals[0]]
    a_vals = after_vals + [after_vals[0]]
    ax_radar.plot(angles, b_vals, "o-", linewidth=2, color=PALETTE["warning"], label="Before")
    ax_radar.fill(angles, b_vals, alpha=0.15, color=PALETTE["warning"])
    ax_radar.plot(angles, a_vals, "o-", linewidth=2, color=PALETTE["success"], label="After")
    ax_radar.fill(angles, a_vals, alpha=0.15, color=PALETTE["success"])
    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels([d.title() for d in dims], size=9)
    ax_radar.set_ylim(0, 100)
    ax_radar.set_title("Quality Dimensions", pad=20, fontweight="bold")
    ax_radar.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    # Grouped bar chart
    ax_bar = fig.add_subplot(gs[0, 1:])
    x = np.arange(len(dims))
    w = 0.35
    bars_b = ax_bar.bar(x - w / 2, before_vals, w, label="Before",
                         color=PALETTE["warning"], alpha=0.85, edgecolor="white")
    bars_a = ax_bar.bar(x + w / 2, after_vals, w, label="After",
                         color=PALETTE["success"], alpha=0.85, edgecolor="white")
    for bar in list(bars_b) + list(bars_a):
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                    f"{h:.0f}%", ha="center", va="bottom", fontsize=8)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([d.title() for d in dims])
    ax_bar.set_ylim(0, 110)
    ax_bar.set_ylabel("Score (%)")
    ax_bar.set_title("Before vs After — Quality Dimensions", fontweight="bold")
    ax_bar.legend()

    # Overall score gauges
    for idx, (label, sc, color) in enumerate([
        ("Before", before_scores.get("overall", 0), PALETTE["warning"]),
        ("After", after_scores.get("overall", 0), PALETTE["success"]),
    ]):
        ax_g = fig.add_subplot(gs[1, idx])
        theta = np.linspace(np.pi, 0, 200)
        ax_g.plot(np.cos(theta), np.sin(theta), color="#E2E8F0", linewidth=15, solid_capstyle="round")
        filled = np.linspace(np.pi, np.pi - np.pi * sc / 100, 200)
        ax_g.plot(np.cos(filled), np.sin(filled), color=color,
                  linewidth=15, solid_capstyle="round")
        ax_g.text(0, -0.1, f"{sc:.1f}%", ha="center", va="center",
                  fontsize=28, fontweight="bold", color=color)
        ax_g.text(0, -0.45, label, ha="center", fontsize=13, color=PALETTE["muted"])
        grade = "A" if sc >= 90 else "B" if sc >= 80 else "C" if sc >= 70 else "D"
        ax_g.text(0, 0.3, f"Grade {grade}", ha="center", fontsize=12,
                  fontweight="bold", color=color)
        ax_g.set_xlim(-1.3, 1.3); ax_g.set_ylim(-0.7, 1.1)
        ax_g.axis("off")
        ax_g.set_title(f"Overall Quality — {label}", fontweight="bold")

    # Improvement table
    ax_tbl = fig.add_subplot(gs[1, 2])
    ax_tbl.axis("off")
    improvements = [(d.title(), f"{b:.1f}%", f"{a:.1f}%", f"+{a-b:.1f}%")
                    for d, b, a in zip(dims, before_vals, after_vals)]
    tbl = ax_tbl.table(
        cellText=improvements,
        colLabels=["Dimension", "Before", "After", "Δ"],
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(PALETTE["bg2"])
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 3:
            cell.set_facecolor("#DCFCE7")
    ax_tbl.set_title("Improvement Summary", fontweight="bold")

    fig.suptitle("📊 Data Quality Dashboard — Before vs After Cleaning",
                 fontsize=16, fontweight="bold", y=1.01)
    return _save(fig, "quality_dashboard.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. COMPLETENESS BAR
# ─────────────────────────────────────────────────────────────────────────────

def plot_completeness(raw: pd.DataFrame, clean: pd.DataFrame) -> str:
    _apply_style()
    cols = raw.columns.tolist()
    raw_comp = (raw.notna().mean() * 100).reindex(cols)
    clean_comp = (clean.notna().mean() * 100).reindex(
        [c for c in cols if c in clean.columns]
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(raw_comp))
    w = 0.35
    ax.bar(x - w / 2, raw_comp.values, w, label="Before",
           color=PALETTE["warning"], alpha=0.85, edgecolor="white")
    ax.bar(x + w / 2,
           [clean_comp.get(c, 100) for c in raw_comp.index], w,
           label="After", color=PALETTE["success"], alpha=0.85, edgecolor="white")
    ax.axhline(100, linestyle="--", color=PALETTE["muted"], linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in raw_comp.index],
                        rotation=0, ha="center", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Completeness (%)")
    ax.set_title("Column Completeness — Before vs After Cleaning", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "completeness_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# 8. SALARY DISTRIBUTION COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def plot_salary_comparison(raw: pd.DataFrame, clean: pd.DataFrame) -> str:
    if "salary" not in raw.columns:
        return ""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, df_, label, color in [
        (axes[0], raw, "Before Cleaning", PALETTE["warning"]),
        (axes[1], clean, "After Cleaning", PALETTE["success"]),
    ]:
        data = pd.to_numeric(df_["salary"], errors="coerce").dropna()
        ax.hist(data, bins=40, color=color, edgecolor="white", linewidth=0.4, alpha=0.85)
        ax.axvline(data.mean(), color=PALETTE["danger"], linestyle="--", linewidth=1.5,
                   label=f"Mean: ${data.mean():,.0f}")
        ax.axvline(data.median(), color=PALETTE["primary"], linestyle=":", linewidth=1.5,
                   label=f"Median: ${data.median():,.0f}")
        ax.set_title(f"Salary Distribution — {label}")
        ax.set_xlabel("Salary (USD)")
        ax.set_ylabel("Count")
        ax.legend()
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k")
        )

    fig.suptitle("Salary Distribution: Before vs After Cleaning", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "salary_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE: generate all standard charts
# ─────────────────────────────────────────────────────────────────────────────

def generate_all(raw: pd.DataFrame, clean: pd.DataFrame,
                 before_scores: dict, after_scores: dict) -> dict[str, str]:
    paths: dict[str, str] = {}
    paths["missing_raw"] = plot_missing_overview(raw, "Raw Dataset Missing Values")
    paths["missing_clean"] = plot_missing_overview(clean, "Clean Dataset Missing Values")
    paths["correlation"] = plot_correlation_heatmap(clean)
    paths["distributions"] = plot_distributions(clean)
    paths["outliers"] = plot_outlier_boxplots(raw, clean)
    paths["categories"] = plot_categories(clean)
    paths["dashboard"] = plot_quality_dashboard(before_scores, after_scores)
    paths["completeness"] = plot_completeness(raw, clean)
    paths["salary"] = plot_salary_comparison(raw, clean)
    return {k: v for k, v in paths.items() if v}
