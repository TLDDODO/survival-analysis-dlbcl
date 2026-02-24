# Survival Analysis in DLBCL: Cox vs MTLR with Multimodal Clinical Features

## Overview

This project compares **Cox Proportional Hazard (CoxPH)** and **Multi-Task Logistic Regression (MTLR)** models for overall survival prediction in Diffuse Large B-Cell Lymphoma (DLBCL), using the Duke 2017 clinical cohort (n = 1,001).

A key focus is evaluating the **incremental predictive value of FISH biomarkers** (BCL2, BCL6, MYC) over clinical variables alone — while handling the non-random missingness (MNAR) inherent to FISH testing in clinical practice.

---

## Dataset

- **Source:** Duke 2017 DLBCL Clinical Cohort (`dlbcl_duke_2017_clinical_data.tsv`)
- **Endpoint:** Overall Survival (months)
- **Censoring:** 0 = alive, 1 = deceased
- **Key features:**
  - *Numeric:* IPI score, Age at Diagnosis, TMB (nonsynonymous)
  - *Categorical:* B Symptoms, CNS Status, Initial Treatment Response, Sex, Testicular Involvement, Tumour Purity, Prognostic Model
  - *FISH biomarkers:* BCL2, BCL6, MYC Fish Status (87.5% missing, MNAR)

---

## Modelling Strategy

Three experimental routes were defined to isolate the effect of FISH data:

| Route | Dataset | Features |
|-------|---------|----------|
| Route 1 | Full cohort (n ≈ 950) | Clinical only |
| Route 2 | FISH subset (n ≈ 125) | Clinical only (fair baseline) |
| Route 3 | FISH subset (n ≈ 125) | Clinical + FISH |

Comparing Route 2 vs Route 3 isolates the **incremental value of FISH** while controlling for sample selection bias.

---

## Methods

- **Missing data:** FISH variables excluded from main model (MNAR, 87.5% missing); IPI total score retained over subcomponents to avoid multicollinearity
- **Preprocessing:** One-hot encoding, StandardScaler fit on train set only, stratified 80/20 split
- **Cox model:** `lifelines.CoxPHFitter` with elastic net regularisation (penalizer=0.1, l1_ratio=0.2)
- **MTLR model:** `pycox` MTLR with MLP backbone ([32, 16] nodes, dropout=0.3, 60 discrete time intervals)
- **Evaluation:** C-index (concordance), time-dependent AUC at Q1/Q2/Q3 of event times

---

## Key Results

| Model | Route | Train C-index | Test C-index |
|-------|-------|:---:|:---:|
| Cox | Route 1 (clinical, full) | 0.83 | 0.88 |
| MTLR | Route 1 (clinical, full) | 0.94 | 0.84 |
| Cox | Route 2 (clinical, FISH subset) | 0.84 | 0.54 |
| MTLR | Route 2 (clinical, FISH subset) | 0.98 | 0.63 |
| Cox | Route 3 (clinical + FISH) | — | ↓ vs Route 2 |
| MTLR | Route 3 (clinical + FISH) | — | ↓ vs Route 2 |

**Key finding:** Adding FISH biomarkers did **not** improve predictive performance. The FISH-tested subset is small and selectively biased (high-risk patients only), introducing selection bias that degrades model generalisation. Clinical variables alone (IPI, age, treatment response) are sufficient for robust survival prediction in this cohort.

---

## Dependencies

```bash
pip install lifelines pycox torchtuples scikit-survival missingno
```

---

## How to Run

1. Download `dlbcl_duke_2017_clinical_data.tsv` from [cBioPortal – Duke 2017](https://www.cbioportal.org/)
2. Place the `.tsv` file in the same directory as the script
3. Run in Google Colab or Jupyter Notebook:

```bash
# In Colab
python g17_multimodal_dlbcl.py

# Or open as notebook in Jupyter
jupyter notebook g17_multimodal_dlbcl.ipynb
```

---

## Project Structure

```
├── g17_multimodal_dlbcl.py       # Main analysis script
├── README.md                      # This file
└── missing_pattern_comparison.png # Generated figure (missing data heatmap)
```

---

## Clinical Implications

- FISH testing in clinical practice is **not random** — it is selectively ordered for high-risk patients, making FISH data MNAR by design
- Models trained on FISH subsets inherit this selection bias, reducing generalisability to the broader population
- Routine clinical variables capture most prognostic information in DLBCL; FISH adds value in molecular subtyping but not necessarily in population-level survival modelling

---

*Academic project — NUS MSc Precision Health and Medicine, 2025–2026*
