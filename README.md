# Survival Analysis in DLBCL: CoxPH vs MTLR

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3](https://img.shields.io/badge/Python-3-blue.svg)](https://www.python.org/)

Compare Cox proportional hazards (CoxPH) and multi-task logistic regression (MTLR) for overall survival prediction in diffuse large B-cell lymphoma (DLBCL), using routine clinical variables and FISH biomarkers from a public real-world clinical cohort.

## Research question and methodology

**Question.** Do CoxPH and MTLR recover comparable overall-survival discrimination in DLBCL, and do BCL2 / BCL6 / MYC FISH calls add predictive value beyond clinical covariates when FISH testing is incomplete and clinically selective?

**Design.** The analysis uses the public Duke 2017 DLBCL clinical table (`dlbcl_duke_2017`, Reddy et al., *Cell* 2017). The endpoint is overall survival in months. Vital status is mapped from `Censored` (`DECEASED` = 1, `LIVING` = 0). FISH fields are treated as missing-not-at-random: they are omitted from the main clinical model and evaluated only on the complete-FISH subset.

Three routes isolate that FISH comparison:

| Route | Cohort after the script’s complete-case filters | Features |
|-------|--------------------------------------------------|----------|
| Route 1 | Clinical complete cases from the full cohort | Clinical only |
| Route 2 | Complete-FISH subset | Clinical only (fair baseline) |
| Route 3 | Complete-FISH subset | Clinical + BCL2 / BCL6 / MYC FISH status |

Route 2 vs Route 3 is the incremental FISH contrast. Route 1 vs Route 2 shows how restriction to the FISH-tested subset changes performance.

Initial Treatment Response is excluded because it is known only after treatment.

```mermaid
flowchart TD
    A["Public cBioPortal table<br/>dlbcl_duke_2017 clinical TSV"] --> B["Load with pandas<br/>df.info / missing-count bar plot"]
    B --> C["Missingness audit<br/>missingno heatmaps with vs without FISH"]
    C --> D["Save missing_pattern_comparison.png"]
    B --> E["Map Censored to Event<br/>drop rows missing OS or Event"]
    E --> F["Feature set used by the models"]
    F --> F1["Numeric: IPI, Age at Diagnosis, TMB nonsynonymous"]
    F --> F2["Categorical: B symptoms, CNS status, prognostic model,<br/>sex, testicular involvement, tumour purity"]
    F --> F3["FISH: BCL2, BCL6, MYC status<br/>held out of the main clinical model"]
    E --> G["Exploratory clinical CoxPH and MTLR block"]
    G --> G1["Complete-case clinical matrix<br/>one-hot encode categoricals"]
    G1 --> G2["StandardScaler on the full matrix<br/>then stratified 80/20 split, random_state=42"]
    G2 --> G3["CoxPHFitter penalizer=0.1, l1_ratio=0.2"]
    G2 --> G4["MTLR MLP 32-16, dropout=0.3<br/>LabTransDiscreteTime 60 bins"]
    G3 --> H["C-index, KM risk quartiles, time-dependent AUC"]
    G4 --> H
    E --> I["train_models three-route comparison"]
    I --> I1["Route 1 clinical full complete cases"]
    I --> I2["Route 2 FISH subset clinical only"]
    I --> I3["Route 3 FISH subset clinical + FISH"]
    I1 --> J["Split first, then one-hot and align columns"]
    I2 --> J
    I3 --> J
    J --> K["StandardScaler fit on train only"]
    K --> L["CoxPH and MTLR on each route"]
    L --> M["Train/test C-index table, heatmaps,<br/>FISH delta C-index Route 3 minus Route 2"]
```

### Modelling details encoded in `g17_multimodal_dlbcl.py`

- **Leakage controls in the exploratory block and the three-route block:** `CNS Relapse` is excluded as a post-baseline event; IPI subcomponents are excluded in favour of the IPI total score; mutation count is excluded in favour of TMB.
- **Cox model:** `lifelines.CoxPHFitter(penalizer=0.1, l1_ratio=0.2)`.
- **MTLR model:** `pycox.models.MTLR` with `torchtuples.practical.MLPVanilla`, hidden sizes `[32, 16]`, dropout `0.3`, Adam `lr=1e-3`, `weight_decay=0.01`, batch size 32, 100 epochs, 60 discrete time cuts.
- **Metrics:** Harrell / time-dependent C-index, Kaplan–Meier curves by predicted-risk quartile, and `sksurv.metrics.cumulative_dynamic_auc` at the 25th, 50th, and 75th percentiles of observed event times.
- **Split:** `train_test_split(..., test_size=0.2, random_state=42, stratify=event)`.

The earlier exploratory Cox/MTLR block scales numeric features on the full complete-case matrix before splitting. The three-route `train_models()` function splits first and fits `StandardScaler` on the training fold only.

## Dataset

The clinical table is **not committed**. Download it from the public study and place it next to the script.

- **Study:** [Diffuse Large B-Cell Lymphoma (Duke, Cell 2017)](https://www.cbioportal.org/study/summary?id=dlbcl_duke_2017)
- **Local filename expected by the script:** `dlbcl_duke_2017_clinical_data.tsv`
- **Citation:** Reddy et al., *Genetic and Functional Drivers of Diffuse Large B Cell Lymphoma*, *Cell* 2017. PMID [28985567](https://pubmed.ncbi.nlm.nih.gov/28985567/)
- **Source cohort size on cBioPortal:** 1,001 patients / 1,001 samples

Required columns used by the script:

- Identifiers / endpoint: `Overall Survival (Months)`, `Censored`
- Numeric: `IPI`, `Age at Diagnosis`, `TMB (nonsynonymous)`
- Categorical: `B Symptoms at Diagnosis`, `CNS Status`, `Prognostic Model`, `Sex`, `Testicular Involvement`, `Tumor Purity`
- FISH: `BCL2 Fish Status`, `BCL6 Fish Status`, `MYC Fish Status`

These records are de-identified public research data. Do not add direct identifiers, local hospital extracts, or other restricted clinical files to this repository.

## Verified findings

The figures below were obtained by executing `g17_multimodal_dlbcl.py` twice on the public cBioPortal `dlbcl_duke_2017` clinical table. Rows were ordered by patient ID. The TSV itself remains outside git.

CoxPH train and test C-indexes were identical across the two runs. MTLR was not seeded, and its C-indexes moved between the same two runs.

### Cohort accounting

| Quantity | Verified value |
|----------|----------------|
| Source patients | 1,001 |
| FISH observed for BCL2, BCL6, and MYC | 125 / 1,001 (876 / 1,001 missing; 87.5%) |
| Rows remaining after dropping missing OS or `Censored` | 962 (305 events, 657 censored) |
| Complete FISH among those 962 rows | 112 |
| Route 1 complete-case clinical cohort | 523 (159 events) |
| Route 2 / Route 3 complete-case FISH subset | 75 (30 events) |

The modelling *n* is smaller than the source cohort because the script uses complete-case filtering on the selected covariates, including IPI and the genomic prognostic-model label.

In the 75-row FISH subset, `CNS Status` is `No` for every row, so one-hot encoding with `drop_first=True` adds no CNS column on Routes 2 and 3.

### CoxPH C-index, three-route comparison

Cox fits with `random_state=42` were identical on both executions of the updated script. Values below are the script’s three-decimal printout. Unrounded summary values for Route 1 were train 0.763560 and test 0.789136.

| Model | Route | Train C-index | Test C-index |
|-------|-------|:-------------:|:------------:|
| CoxPH | Route 1: clinical, full complete cases (*n* = 523, 159 events; test *n* = 105, 32 events) | 0.764 | 0.789 |
| CoxPH | Route 2: clinical, FISH subset (*n* = 75, 30 events; test *n* = 15, 6 events) | 0.804 | 0.683 |
| CoxPH | Route 3: clinical + FISH, FISH subset (*n* = 75, 30 events; test *n* = 15, 6 events) | 0.817 | 0.750 |

Adding FISH changed the Route 2 → Route 3 CoxPH test C-index from 0.683 to 0.750 (+0.067). The FISH-route test set is 15 patients and 6 events, so that delta is a sample-limited contrast, not a stable clinical claim.

The exploratory clinical CoxPH block uses the same 523-row matrix but standardizes numeric columns on the full complete-case matrix before the split. On this table it reproduced the Route 1 C-indexes: train 0.764 and test 0.789. Time-dependent AUCs on that block were 0.737 at 13.3 months, 0.783 at 38.3 months, and 0.841 at 80.2 months.

### MTLR

The committed MTLR training loop does **not** set a NumPy / PyTorch seed. The same two executions of the script that fixed the CoxPH numbers produced different MTLR C-indexes. Figures below are that pair of runs, printed to three decimals by the script.

| Model | Route | Run A train / test | Run B train / test |
|-------|-------|--------------------|--------------------|
| MTLR | Route 1 | 0.793 / 0.744 | 0.796 / 0.765 |
| MTLR | Route 2 | 0.837 / 0.600 | 0.812 / 0.667 |
| MTLR | Route 3 | 0.869 / 0.783 | 0.867 / 0.683 |

The exploratory MTLR block, which uses the pre-split scaling, also moved: Run A train/test 0.791/0.764 and Run B 0.797/0.740. FISH-route MTLR scores still move between unseeded runs. This repository treats CoxPH numbers as the reproducible headline metrics and treats MTLR numbers as run-dependent until a seed is added in a later analysis change.

## Repository structure

| Path | Role |
|------|------|
| [`g17_multimodal_dlbcl.py`](g17_multimodal_dlbcl.py) | Full analysis script exported from Colab: missingness plots, CoxPH, MTLR, and the three-route comparison |
| [`requirements.txt`](requirements.txt) | Python dependencies imported by the script |
| [`README.md`](README.md) | Study question, workflow, verified findings, and reproduction notes |
| [`LICENSE`](LICENSE) | MIT license |
| [`.gitignore`](.gitignore) | OS junk, Python/Jupyter caches, local TSV extracts, and the runtime missingness figure |

There is no notebook file in this repository. `g17_multimodal_dlbcl.ipynb` is not present. The script writes `missing_pattern_comparison.png` at runtime; that figure is generated locally and is not stored in git.

## Quick start

```bash
git clone https://github.com/TLDDODO/survival-analysis-dlbcl.git
cd survival-analysis-dlbcl
python3 -m pip install -r requirements.txt
```

1. Open the [Duke 2017 clinical data page](https://www.cbioportal.org/study/clinicalData?id=dlbcl_duke_2017) and download the clinical table.
2. Save it as `dlbcl_duke_2017_clinical_data.tsv` in the repository root.
3. Run the analysis:

```bash
python3 g17_multimodal_dlbcl.py
```

The script prints cohort sizes, CoxPH summaries, C-index values, time-dependent AUCs, and the three-route summary table. It also writes `missing_pattern_comparison.png`.

Google Colab remains a valid environment: upload the script and TSV, install `requirements.txt`, and run the cells. The original Colab `!pip` line is commented so the same file can run as ordinary Python.

## Reproducibility notes

- Place the TSV in the working directory; the script reads `dlbcl_duke_2017_clinical_data.tsv` by relative path. It does not sort rows. `train_test_split` uses row order, so a file in a different order can change the C-index without changing the cohort definition.
- The CoxPH results above used the public table ordered by patient ID and the script’s `random_state=42` split.
- This verification used Python 3.12, lifelines 0.30.3, and scikit-learn 1.9.1. Requirements in `requirements.txt` remain unpinned.
- MTLR results are not seed-controlled in the current script.
- Re-download the clinical table from cBioPortal rather than copying values from this README into a new extract. The local table used for the numbers above was assembled from the cBioPortal clinical-data API using the study’s display names. It is not a byte-for-byte copy of a browser download.

## License

This project is released under the [MIT License](LICENSE). Copyright (c) 2026 Yu Chen.

Academic project, NUS MSc Precision Health and Medicine, 2025–2026.
