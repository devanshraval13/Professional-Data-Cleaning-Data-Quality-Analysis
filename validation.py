"""
validation.py — Schema, Range, Uniqueness and Consistency Validation.
Run BEFORE cleaning (audit) and AFTER cleaning (QA gate).
"""

import re
import numpy as np
import pandas as pd
from typing import Optional
from utils import logger

EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[a-z]{2,}$", re.IGNORECASE)

# ─────────────────────────────────────────────────────────────────────────────
# DATA QUALITY SCORE
# ─────────────────────────────────────────────────────────────────────────────

def compute_quality_score(df: pd.DataFrame) -> dict:
    """
    Weighted quality score across five dimensions:
    Completeness 30%, Uniqueness 25%, Validity 20%, Consistency 15%, Timeliness 10%
    """
    n = len(df)
    scores: dict[str, float] = {}

    # Completeness — fraction of non-null cells
    total_cells = df.size
    non_null = df.notna().sum().sum()
    scores["completeness"] = round(non_null / total_cells * 100, 2) if total_cells else 0

    # Uniqueness — rows that are not duplicated
    scores["uniqueness"] = round((1 - df.duplicated().sum() / n) * 100, 2) if n else 0

    # Validity — numeric cols in plausible range
    validity_checks: list[bool] = []
    if "age" in df.columns:
        validity_checks.append(pd.to_numeric(df["age"], errors='coerce').between(16, 100, inclusive="both").mean() * 100)
    if "salary" in df.columns:
        validity_checks.append(pd.to_numeric(df["salary"], errors='coerce').between(0, 1_000_000, inclusive="both").mean() * 100)
    if "satisfaction_score" in df.columns:
        validity_checks.append(pd.to_numeric(df["satisfaction_score"], errors='coerce').between(1, 10, inclusive="both").mean() * 100)
    scores["validity"] = round(float(np.mean(validity_checks)), 2) if validity_checks else 100.0

    # Consistency — key categoricals have no nulls post-cleaning
    cat_cols = [c for c in ["gender", "department", "country", "performance_rating"] if c in df.columns]
    if cat_cols:
        scores["consistency"] = round(
            df[cat_cols].notna().all(axis=1).mean() * 100, 2
        )
    else:
        scores["consistency"] = 100.0

    # Timeliness — hire_date exists and not in future
    if "hire_date" in df.columns:
        today = pd.Timestamp.today()
        hd = pd.to_datetime(df["hire_date"], errors="coerce")
        valid_dates = hd.notna() & (hd <= today)
        scores["timeliness"] = round(valid_dates.mean() * 100, 2)
    else:
        scores["timeliness"] = 100.0

    weights = {"completeness": 0.30, "uniqueness": 0.25,
               "validity": 0.20, "consistency": 0.15, "timeliness": 0.10}
    overall = sum(scores[k] * weights[k] for k in weights)
    scores["overall"] = round(overall, 2)

    return scores


# ─────────────────────────────────────────────────────────────────────────────
# FULL AUDIT REPORT
# ─────────────────────────────────────────────────────────────────────────────

def audit_report(df: pd.DataFrame, label: str = "Dataset") -> dict:
    """Generate a comprehensive data quality audit report dict."""
    report: dict = {"label": label, "shape": df.shape}

    # Missing values
    mv = df.isna().sum()
    mv_pct = (mv / len(df) * 100).round(2)
    report["missing"] = pd.DataFrame({
        "missing_count": mv,
        "missing_pct": mv_pct,
        "dtype": df.dtypes,
    }).to_dict()

    # Duplicates
    report["exact_duplicates"] = int(df.duplicated().sum())
    if "email" in df.columns:
        report["email_duplicates"] = int(df["email"].dropna().duplicated().sum())

    # Unique values per column
    report["unique_counts"] = df.nunique().to_dict()

    # Numeric stats
    report["numeric_stats"] = df.describe(include=[np.number]).round(2).to_dict()

    # Categorical stats
    cat_df = df.select_dtypes(include=["object", "category"])
    if not cat_df.empty:
        report["categorical_top"] = {
            col: df[col].value_counts(dropna=False).head(5).to_dict()
            for col in cat_df.columns
        }

    # Negative values in numeric cols
    negatives: dict[str, int] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        n = int((df[col] < 0).sum())
        if n:
            negatives[col] = n
    report["negative_values"] = negatives

    # Quality score
    report["quality_score"] = compute_quality_score(df)

    return report


# ─────────────────────────────────────────────────────────────────────────────
# POST-CLEAN VALIDATION GATE
# ─────────────────────────────────────────────────────────────────────────────

def validate_clean_dataset(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Hard validation rules that the cleaned dataset MUST pass.
    Returns (passed: bool, failures: list[str]).
    """
    failures: list[str] = []

    def check(condition: bool, msg: str):
        if not condition:
            failures.append(msg)

    # No exact duplicates
    check(df.duplicated().sum() == 0, "FAIL: Exact duplicates remain.")

    # Critical columns must have <5% nulls after cleaning
    for col in ["age", "salary", "department", "gender"]:
        if col in df.columns:
            null_pct = df[col].isna().mean() * 100
            check(null_pct < 5, f"FAIL: '{col}' still has {null_pct:.1f}% nulls (threshold 5%).")

    # Age range
    if "age" in df.columns:
        bad = ((df["age"] < 16) | (df["age"] > 100)).sum()
        check(bad == 0, f"FAIL: {bad} ages outside [16, 100].")

    # Salary non-negative
    if "salary" in df.columns:
        bad = (df["salary"] < 0).sum()
        check(bad == 0, f"FAIL: {bad} negative salary values remain.")

    # Satisfaction range
    if "satisfaction_score" in df.columns:
        bad = ((df["satisfaction_score"] < 1) | (df["satisfaction_score"] > 10)).sum()
        check(bad == 0, f"FAIL: {bad} satisfaction scores outside [1, 10].")

    # hire_date not in future
    if "hire_date" in df.columns:
        future = (df["hire_date"] > pd.Timestamp.today()).sum()
        check(future == 0, f"FAIL: {future} hire_dates are in the future.")

    passed = len(failures) == 0
    status = "✅ ALL CHECKS PASSED" if passed else f"❌ {len(failures)} CHECK(S) FAILED"
    logger.info(f"Validation gate: {status}")
    if failures:
        for f in failures:
            logger.warning(f)
    return passed, failures


# ─────────────────────────────────────────────────────────────────────────────
# PRETTY PRINT
# ─────────────────────────────────────────────────────────────────────────────

def print_quality_score(scores: dict) -> None:
    bar_width = 30
    print("\n┌─────────────────────────────────────────────┐")
    print("│         DATA QUALITY SCORECARD               │")
    print("├──────────────────┬───────────┬───────────────┤")
    print("│ Dimension        │   Score   │ Bar           │")
    print("├──────────────────┼───────────┼───────────────┤")
    dims = ["completeness", "uniqueness", "validity", "consistency", "timeliness"]
    for d in dims:
        s = scores.get(d, 0)
        filled = int(s / 100 * bar_width)
        bar = "█" * filled + "░" * (bar_width - filled)
        print(f"│ {d.capitalize():<16} │  {s:>6.2f}%  │ {bar[:14]} │")
    print("├──────────────────┼───────────┼───────────────┤")
    ov = scores.get("overall", 0)
    grade = "A" if ov >= 90 else "B" if ov >= 80 else "C" if ov >= 70 else "D"
    print(f"│ {'OVERALL':<16} │  {ov:>6.2f}%  │ Grade: {grade:<6}  │")
    print("└──────────────────┴───────────┴───────────────┘")
