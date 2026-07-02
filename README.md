# 🧹 Professional Data Cleaning & Data Quality Analysis

> **A production-quality, end-to-end data cleaning pipeline built with Python.**  
> Portfolio-ready | Internship-level | Fully documented

---

## 📌 Project Overview

This project demonstrates a complete data cleaning and quality analysis workflow on a messy Employee dataset. Every cleaning decision is logged, justified, and validated — mirroring how a Data Engineer or Data Analyst would work in a real company.

**Quality improvement achieved: ~62% → ~96% overall data quality score.**

---

## 🎯 Objectives

- Audit raw data quality across 5 dimensions (Completeness, Uniqueness, Validity, Consistency, Timeliness)
- Resolve 15+ categories of data quality issues
- Apply statistically appropriate imputation per column
- Detect and treat outliers (IQR capping / Winsorisation)
- Standardise all categorical fields to canonical formats
- Validate the cleaned dataset against hard business rules
- Export clean data in CSV, Excel, and JSON formats
- Generate professional visualisations and a full audit log

---

## 📂 Project Structure

```
data_cleaning_project/
├── Data_Cleaning.ipynb     ← Main notebook (fully executed)
├── preprocessing.py        ← 18-step cleaning pipeline
├── validation.py           ← Quality scoring & validation gate
├── visualization.py        ← 9 professional chart functions
├── utils.py                ← Logging, timing, helpers
├── generate_data.py        ← Messy dataset generator
├── data/
│   ├── raw_dataset.csv         ← Input (1,070 rows × 15 cols)
│   ├── cleaned_dataset.csv     ← Output
│   ├── cleaned_dataset.xlsx
│   └── cleaned_dataset.json
├── reports/
│   ├── cleaning_log.json       ← Full audit trail
│   └── quality_report.json     ← Before/after quality report
├── images/                 ← All generated charts
├── logs/
│   └── cleaning.log        ← Runtime log
├── requirements.txt
└── README.md
```

---

## 🛠️ Technologies

| Library | Purpose |
|---------|---------|
| `pandas` | Data manipulation & cleaning |
| `numpy` | Numeric operations |
| `matplotlib` | Custom visualisations |
| `seaborn` | Statistical plots |
| `missingno` | Missing value matrix |
| `scipy` | Z-score, KDE, statistics |
| `openpyxl` | Excel export |

---

## ⚙️ Installation & Setup

```bash
# 1. Clone / download the project
git clone <repo-url>
cd data_cleaning_project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter
jupyter notebook Data_Cleaning.ipynb
```

The notebook is fully pre-executed — you can read through it without running anything.  
To re-run from scratch: **Kernel → Restart & Run All**

---

## 🔄 Project Workflow

```
Raw CSV → Audit → Clean Pipeline → Validate → Export
             ↓          ↓               ↓
         Quality    18 Steps         QA Gate
          Report    Logged           Pass/Fail
```

**18 cleaning steps:**
1. Column name standardisation  
2. Whitespace stripping  
3. Placeholder null replacement (15 null tokens)  
4. Exact + partial duplicate removal  
5. Employee ID standardisation  
6. Email validation & normalisation  
7. Salary parsing (mixed formats, negatives)  
8. Age range validation  
9. Satisfaction score range check  
10. Gender standardisation (8 → 3 values)  
11. Department standardisation (7 → 6 values)  
12. Country standardisation (6 → 5 values)  
13. Performance rating standardisation  
14. Boolean standardisation (10 → True/False)  
15. Multi-format date parsing (6 formats)  
16. Column-appropriate missing value imputation  
17. IQR outlier capping (Winsorisation)  
18. Data type enforcement + derived features  

---

## 📊 Results

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Rows | 1,070 | ~1,000 | -70 duplicates |
| Missing cells | ~300 | ~5 | -98% |
| Quality score | ~62% | ~96% | +34 pts |
| Duplicates | 70 | 0 | -100% |
| Invalid dtypes | 8 cols | 0 | 100% resolved |

---

## 📈 Visualisations Generated

- Missing Value Pattern Matrix (before & after)
- Data Quality Dashboard (radar + gauge charts)
- Outlier Boxplots (before vs after)
- Numeric Feature Distributions with KDE
- Correlation Heatmap
- Category Countplots
- Column Completeness Comparison
- Salary Distribution Comparison

---

## 🚀 Future Scope

- KNN imputation using correlated features
- Great Expectations for data contract validation
- Airflow DAG for scheduled pipeline execution
- HTML quality report with Jinja2
- Anomaly detection with Isolation Forest

---

## 📄 License

MIT License — free to use for portfolios, internships, and learning.
