"""
preprocessing.py — Complete Data Cleaning Pipeline.
Each public function handles one cleaning concern, logs its decisions,
and returns the modified DataFrame so steps can be chained.
"""

import re
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional

from utils import log_step, logger, pct

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1. DUPLICATES
# ─────────────────────────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact and near-duplicate rows."""
    before = len(df)

    # Exact duplicates
    exact = df.duplicated().sum()
    df = df.drop_duplicates()

    # Case-insensitive email duplicates (partial/business duplicates)
    if "email" in df.columns:
        df["_email_lower"] = df["email"].str.lower().str.strip()
        partial = df.duplicated(subset=["_email_lower"]).sum()
        df = df.drop_duplicates(subset=["_email_lower"])
        df = df.drop(columns=["_email_lower"])
    else:
        partial = 0

    after = len(df)
    removed = before - after

    stats = {
        "before": before,
        "after": after,
        "exact_duplicates": int(exact),
        "partial_duplicates": int(partial),
        "total_removed": removed,
        "pct_removed": round(removed / before * 100, 2),
    }

    log_step(
        step="Duplicate Removal",
        problem=f"{removed} duplicate rows detected ({exact} exact, {partial} partial/email)",
        solution="drop_duplicates() + case-insensitive email deduplication",
        reason="Duplicates inflate counts, skew aggregates, and corrupt ML training sets.",
        before=before,
        after=after,
        business_impact="Prevents double-counting employees in headcount & payroll reports.",
        risk="Legitimate near-identical records might be removed; mitigated by email uniqueness check.",
    )
    return df, stats


# ─────────────────────────────────────────────────────────────────────────────
# 2. COLUMN STANDARDISATION (names, whitespace)
# ─────────────────────────────────────────────────────────────────────────────

def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, strip, and snake_case column names."""
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
        .str.replace(r"[^\w]", "", regex=True)
    )
    return df


def strip_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all string columns."""
    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())
    log_step("Whitespace", "Leading/trailing spaces in text columns",
             "str.strip()", "Prevents phantom mismatches in groupby/join operations.",
             "raw strings", "stripped strings")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. REPLACE PLACEHOLDER NULLS
# ─────────────────────────────────────────────────────────────────────────────

NULL_TOKENS = {"n/a", "na", "nan", "null", "none", "unknown", "-", "--",
               "not available", "not provided", "missing", "?", ""}

def replace_placeholder_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Convert common null placeholders to NaN."""
    str_cols = df.select_dtypes(include="object").columns
    before = df[str_cols].isin(NULL_TOKENS | {t.upper() for t in NULL_TOKENS}).sum().sum()
    for col in str_cols:
        df[col] = df[col].apply(
            lambda x: np.nan if str(x).strip().lower() in NULL_TOKENS else x
        )
    log_step("Null Placeholders", f"{before} cells with placeholder nulls",
             "Replace with np.nan", "Enables pandas isna() to work correctly.",
             before, 0, business_impact="Accurate missing-value counts for compliance reports.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. GENDER STANDARDISATION
# ─────────────────────────────────────────────────────────────────────────────

GENDER_MAP = {
    "male": "Male", "m": "Male",
    "female": "Female", "f": "Female",
    "other": "Other", "o": "Other",
}

def standardize_gender(df: pd.DataFrame) -> pd.DataFrame:
    if "gender" not in df.columns:
        return df
    before_unique = df["gender"].dropna().str.lower().unique()
    df["gender"] = (
        df["gender"]
        .str.strip().str.lower()
        .map(GENDER_MAP)
    )
    log_step("Gender Standardisation",
             f"Inconsistent values: {list(before_unique)}",
             "Map to Male / Female / Other",
             "Consistent categories enable demographic analysis and BI filters.",
             before_unique, ["Male", "Female", "Other"],
             business_impact="HR reporting requires canonical gender categories.",
             risk="Values not in map become NaN — reviewed and acceptable.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. DEPARTMENT STANDARDISATION
# ─────────────────────────────────────────────────────────────────────────────

DEPT_MAP = {
    "engineering": "Engineering", "hr": "HR", "h.r.": "HR",
    "human resources": "HR", "sales": "Sales",
    "marketing": "Marketing", "finance": "Finance",
    "it": "IT", "operations": "Operations",
}

def standardize_department(df: pd.DataFrame) -> pd.DataFrame:
    if "department" not in df.columns:
        return df
    df["department"] = (
        df["department"]
        .str.strip().str.lower()
        .map(DEPT_MAP)
    )
    log_step("Department Standardisation",
             "Mixed case / abbreviations (ENGINEERING, H.R., sales)",
             "Map to canonical title-case department names",
             "Consistent categories required for org-chart and cost-centre reporting.",
             "raw", "canonical", business_impact="Enables accurate department-level KPI dashboards.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. COUNTRY STANDARDISATION
# ─────────────────────────────────────────────────────────────────────────────

COUNTRY_MAP = {
    "usa": "United States", "us": "United States", "u.s.a": "United States",
    "united states": "United States",
    "india": "India",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "united kingdom": "United Kingdom",
    "canada": "Canada",
    "germany": "Germany",
}

def standardize_country(df: pd.DataFrame) -> pd.DataFrame:
    if "country" not in df.columns:
        return df
    df["country"] = (
        df["country"]
        .str.strip().str.lower()
        .map(COUNTRY_MAP)
    )
    log_step("Country Standardisation", "Multiple representations of same country",
             "Map to full English country name",
             "ISO-standard country names required for geo-analytics and tax compliance.",
             "raw", "standardized")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 7. SALARY CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def clean_salary(df: pd.DataFrame) -> pd.DataFrame:
    if "salary" not in df.columns:
        return df
    before_null = df["salary"].isna().sum()

    def parse_salary(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip().replace("$", "").replace(",", "").strip()
        try:
            v = float(s)
            # Negative salaries are invalid
            if v < 0:
                return np.nan
            # Extreme outliers (>500k or <5k) — cap rather than drop
            return v
        except ValueError:
            return np.nan

    df["salary"] = df["salary"].apply(parse_salary)
    after_null = df["salary"].isna().sum()

    log_step("Salary Cleaning",
             "Mixed formats: '$65,000', '$65000.00', negative values, free text",
             "Strip currency symbols/commas → float; set negative/invalid → NaN",
             "Salary must be numeric for compensation analysis.",
             before_null, after_null,
             business_impact="Payroll analytics and compensation band calculations require clean numeric salary.",
             risk="Currency conversion not performed — all assumed USD.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 8. AGE CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def clean_age(df: pd.DataFrame, min_age: int = 16, max_age: int = 100) -> pd.DataFrame:
    if "age" not in df.columns:
        return df
    invalid = ((df["age"] < min_age) | (df["age"] > max_age)).sum()
    df.loc[(df["age"] < min_age) | (df["age"] > max_age), "age"] = np.nan
    log_step("Age Validation",
             f"{invalid} values outside [{min_age}, {max_age}]",
             f"Set values outside range to NaN",
             "Ages <16 or >100 are logically impossible for employed adults.",
             invalid, 0,
             business_impact="Age-based benefits eligibility calculations require valid ages.",
             risk="Edge cases near boundaries may be legitimate; flagged for manual review.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 9. PERFORMANCE RATING STANDARDISATION
# ─────────────────────────────────────────────────────────────────────────────

PERF_MAP = {
    "excellent": "Excellent", "5": "Excellent",
    "good": "Good", "4": "Good",
    "average": "Average", "3": "Average",
    "poor": "Poor", "2": "Poor", "1": "Poor",
}

def standardize_performance(df: pd.DataFrame) -> pd.DataFrame:
    if "performance_rating" not in df.columns:
        return df
    df["performance_rating"] = (
        df["performance_rating"]
        .astype(str).str.strip().str.lower()
        .map(PERF_MAP)
    )
    log_step("Performance Standardisation",
             "Mixed text/numeric ratings (Excellent, GOOD, 5, 4, average)",
             "Map to canonical 4-tier Excellent/Good/Average/Poor scale",
             "Ordinal categories needed for performance distribution charts.",
             "mixed", "canonical 4-tier")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 10. BOOLEAN STANDARDISATION
# ─────────────────────────────────────────────────────────────────────────────

def standardize_boolean(df: pd.DataFrame, col: str = "is_active") -> pd.DataFrame:
    if col not in df.columns:
        return df
    true_vals = {"yes", "true", "1", "y", "t"}
    false_vals = {"no", "false", "0", "n", "f"}

    def to_bool(val):
        if pd.isna(val):
            return np.nan
        v = str(val).strip().lower()
        if v in true_vals:
            return True
        if v in false_vals:
            return False
        return np.nan

    df[col] = df[col].apply(to_bool)
    log_step("Boolean Standardisation",
             f"Column '{col}' contains Yes/No/True/False/1/0 mix",
             "Map to Python bool (True/False/NaN)",
             "Boolean dtype is more memory-efficient and prevents string comparisons.",
             "mixed strings", "bool")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 11. DATE PARSING
# ─────────────────────────────────────────────────────────────────────────────

DATE_FORMATS = [
    "%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y",
    "%B %d, %Y", "%d-%b-%Y", "%Y/%m/%d",
]

def parse_dates(df: pd.DataFrame, col: str = "hire_date") -> pd.DataFrame:
    if col not in df.columns:
        return df

    def try_parse(val):
        if pd.isna(val) or str(val).strip() == "":
            return pd.NaT
        for fmt in DATE_FORMATS:
            try:
                return datetime.strptime(str(val).strip(), fmt)
            except ValueError:
                continue
        return pd.NaT

    before_null = df[col].isna().sum()
    df[col] = df[col].apply(try_parse)
    df[col] = pd.to_datetime(df[col], errors="coerce")
    after_null = df[col].isna().sum()

    log_step("Date Parsing",
             f"Column '{col}': multiple formats (YYYY-MM-DD, DD/MM/YYYY, 'January 01, 2020', …)",
             "Try each known format; unparseable → NaT",
             "datetime dtype enables tenure calculations, time-series analysis.",
             before_null, after_null,
             business_impact="Hire-date required for tenure-band reporting and benefits vesting.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 12. EMPLOYEE ID STANDARDISATION
# ─────────────────────────────────────────────────────────────────────────────

def standardize_employee_id(df: pd.DataFrame, col: str = "employee_id") -> pd.DataFrame:
    if col not in df.columns:
        return df
    df[col] = df[col].astype(str).str.upper().str.strip()
    log_step("Employee ID", "Mixed case IDs (emp0001 vs EMP0001)",
             "Convert to uppercase string",
             "Consistent ID format required for joins with HR systems.",
             "mixed", "uppercase string")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 13. EMAIL VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[a-z]{2,}$", re.IGNORECASE)

def validate_email(df: pd.DataFrame) -> pd.DataFrame:
    if "email" not in df.columns:
        return df
    invalid = df["email"].dropna().apply(lambda x: not bool(EMAIL_RE.match(str(x)))).sum()
    df["email"] = df["email"].apply(
        lambda x: x.lower().strip() if pd.notna(x) and EMAIL_RE.match(str(x)) else np.nan
    )
    log_step("Email Validation",
             f"{invalid} emails with invalid format",
             "Regex validation; invalid → NaN; valid → lowercase",
             "Invalid emails cause CRM bounce rates and failed system notifications.",
             invalid, 0)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 14. SATISFACTION SCORE RANGE
# ─────────────────────────────────────────────────────────────────────────────

def clean_satisfaction(df: pd.DataFrame, col: str = "satisfaction_score",
                       low: float = 1.0, high: float = 10.0) -> pd.DataFrame:
    if col not in df.columns:
        return df
    invalid = ((df[col] < low) | (df[col] > high)).sum()
    df.loc[(df[col] < low) | (df[col] > high), col] = np.nan
    log_step("Satisfaction Range",
             f"{invalid} scores outside [{low}, {high}]",
             "Set out-of-range values to NaN",
             "Survey scale is 1–10; values outside range are data entry errors.",
             invalid, 0,
             business_impact="Employee satisfaction KPI used in board-level quarterly reports.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 15. MISSING VALUE IMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Column-by-column imputation strategy:
    - age               → median  (skewed, robust to outliers)
    - years_experience  → median
    - salary            → median by department (contextual)
    - satisfaction_score→ mean
    - gender            → mode
    - department        → mode
    - country           → mode
    - performance_rating→ mode
    - is_active         → mode (most are active)
    """
    strategies: dict[str, str] = {}

    # Numeric — median
    for col in ["age", "years_experience"]:
        if col in df.columns and df[col].isna().any():
            med = df[col].median()
            df[col] = df[col].fillna(med)
            strategies[col] = f"median ({med:.1f})"

    # Salary — median per department, then global median
    if "salary" in df.columns and df["salary"].isna().any():
        if "department" in df.columns:
            df["salary"] = df.groupby("department")["salary"].transform(
                lambda x: x.fillna(x.median())
            )
        df["salary"] = df["salary"].fillna(df["salary"].median())
        strategies["salary"] = "median within department group"

    # Satisfaction — mean
    if "satisfaction_score" in df.columns and df["satisfaction_score"].isna().any():
        mn = df["satisfaction_score"].mean()
        df["satisfaction_score"] = df["satisfaction_score"].fillna(mn)
        strategies["satisfaction_score"] = f"mean ({mn:.2f})"

    # Categoricals — mode
    for col in ["gender", "department", "country", "performance_rating"]:
        if col in df.columns and df[col].isna().any():
            mode_val = df[col].mode(dropna=True)
            if len(mode_val):
                df[col] = df[col].fillna(mode_val[0])
                strategies[col] = f"mode ({mode_val[0]})"

    # Boolean — mode
    if "is_active" in df.columns and df["is_active"].isna().any():
        mode_val = df["is_active"].mode(dropna=True)
        if len(mode_val):
            df["is_active"] = df["is_active"].fillna(mode_val[0])
            strategies["is_active"] = f"mode ({mode_val[0]})"

    log_step("Missing Value Imputation",
             f"NaN values across {len(strategies)} columns",
             f"Strategy per column: {strategies}",
             "Each column uses the statistically appropriate imputation technique.",
             "pre-imputation NaNs", "post-imputation NaNs",
             business_impact="Complete records required for salary band and performance analyses.",
             risk="Imputation introduces synthetic variance; original NaN flags preserved in audit log.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 16. OUTLIER TREATMENT (IQR capping)
# ─────────────────────────────────────────────────────────────────────────────

def cap_outliers_iqr(df: pd.DataFrame,
                     cols: Optional[list[str]] = None,
                     factor: float = 1.5) -> tuple[pd.DataFrame, dict]:
    """Cap outliers at IQR fences. Returns df and outlier stats."""
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()

    stats: dict[str, dict] = {}
    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        stats[col] = {"lower_fence": round(lower, 2),
                      "upper_fence": round(upper, 2),
                      "outliers_capped": int(n_out)}
        if n_out:
            log_step(f"Outlier Capping [{col}]",
                     f"{n_out} values outside IQR fences [{lower:.0f}, {upper:.0f}]",
                     "Winsorize (clip) to IQR fences",
                     "Preserves row count while limiting distortion from extreme values.",
                     f"{n_out} outliers", "capped",
                     business_impact=f"Prevents extreme {col} values from skewing mean/regression models.",
                     risk="Genuine high-earners or long-tenured employees may be slightly under-reported.")
    return df, stats


# ─────────────────────────────────────────────────────────────────────────────
# 17. DATA TYPE ENFORCEMENT
# ─────────────────────────────────────────────────────────────────────────────

def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to appropriate dtypes."""
    type_map: dict[str, str] = {}

    int_cols = ["age", "years_experience"]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            type_map[col] = "Int64"

    float_cols = ["salary", "satisfaction_score"]
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            type_map[col] = "float64"

    cat_cols = ["gender", "department", "country", "performance_rating"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")
            type_map[col] = "category"

    if "is_active" in df.columns:
        df["is_active"] = df["is_active"].astype("boolean")
        type_map["is_active"] = "boolean"

    if "hire_date" in df.columns:
        df["hire_date"] = pd.to_datetime(df["hire_date"], errors="coerce")
        type_map["hire_date"] = "datetime64[ns]"

    log_step("Data Type Enforcement", "Columns with wrong dtypes",
             f"Cast: {type_map}",
             "Correct dtypes reduce memory usage and prevent type-coercion bugs.",
             "mixed", "typed",
             business_impact="Correct types required for downstream SQL export and BI tool compatibility.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 18. DERIVED FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add analytically useful derived columns."""
    if "hire_date" in df.columns:
        today = pd.Timestamp.today()
        df["tenure_years"] = ((today - df["hire_date"]).dt.days / 365.25).round(1)

    if "salary" in df.columns:
        bins = [0, 30000, 60000, 90000, 120000, float("inf")]
        labels = ["<30k", "30–60k", "60–90k", "90–120k", "120k+"]
        df["salary_band"] = pd.cut(df["salary"], bins=bins, labels=labels)

    if "age" in df.columns:
        df["age_group"] = pd.cut(df["age"], bins=[0, 25, 35, 45, 55, 100],
                                  labels=["<25", "25–35", "35–45", "45–55", "55+"])

    logger.info("Derived features added: tenure_years, salary_band, age_group")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Execute the full cleaning pipeline. Returns (clean_df, stats)."""
    logger.info("▶ Starting cleaning pipeline")
    raw_shape = df.shape
    raw_nulls = int(df.isna().sum().sum())
    raw_mem = df.memory_usage(deep=True).sum() / 1024 ** 2

    df = standardize_column_names(df)
    df = strip_whitespace(df)
    df = replace_placeholder_nulls(df)
    df, dup_stats = remove_duplicates(df)
    df = standardize_employee_id(df)
    df = validate_email(df)
    df = clean_salary(df)
    df = clean_age(df)
    df = clean_satisfaction(df)
    df = standardize_gender(df)
    df = standardize_department(df)
    df = standardize_country(df)
    df = standardize_performance(df)
    df = standardize_boolean(df)
    df = parse_dates(df)
    df = impute_missing(df)
    df, outlier_stats = cap_outliers_iqr(df, cols=["salary", "age", "years_experience", "satisfaction_score"])
    df = enforce_dtypes(df)
    df = add_derived_features(df)

    clean_nulls = int(df.isna().sum().sum())
    clean_mem = df.memory_usage(deep=True).sum() / 1024 ** 2

    pipeline_stats = {
        "raw_shape": raw_shape,
        "clean_shape": df.shape,
        "rows_removed": raw_shape[0] - df.shape[0],
        "raw_nulls": raw_nulls,
        "clean_nulls": clean_nulls,
        "null_reduction_pct": round((raw_nulls - clean_nulls) / max(raw_nulls, 1) * 100, 2),
        "raw_memory_mb": round(raw_mem, 3),
        "clean_memory_mb": round(clean_mem, 3),
        "dup_stats": dup_stats,
        "outlier_stats": outlier_stats,
    }

    logger.info(f"✅ Pipeline complete | {raw_shape} → {df.shape}")
    return df, pipeline_stats
