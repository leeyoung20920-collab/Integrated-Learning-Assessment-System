# Integrated Learning Assessment System

## Overview

This repository provides the core analysis code and key derived outputs for the manuscript:

**Baseline-conditioned spatial heterogeneity in ensemble-learning correction for global hourly sea-level reconstruction**

The repository was prepared to improve the transparency and reproducibility of the multi-step evaluation framework used in the study. It contains the core scripts for station-level assessment, threshold-sensitivity analysis, and representative output tables for the three ensemble-learning algorithms examined in the manuscript.

The purpose of this repository is not to redistribute the full third-party observational database, but to document the analytical workflow, expose the main decision logic, and provide the code necessary to reproduce the principal classification and sensitivity-analysis procedures described in the paper.

---

## Study objective

This study evaluates whether ensemble-learning correction can **genuinely** improve global hourly sea-level reconstruction beyond a physical tidal baseline. To avoid treating simple error reduction as credible improvement, the framework combines:

1. **physical-baseline validity screening**  
2. **mathematical-artefact detection**  
3. **multi-metric performance evaluation**  
4. **statistical significance testing**  
5. **five-level integrated classification**

The framework is applied to corrected results generated for 528 UHSLC tide-gauge stations using three ensemble-learning algorithms:

- Extra Trees (ET)
- Random Forest (RF)
- Gradient Boosting (GB)

---

## Repository contents

### Core scripts

- **Integrated Learning Assessment System.py**  
  Main evaluation framework used for station-level assessment.  
  This script implements:
  - physical-model validity screening
  - mathematical-artefact detection
  - 12 performance metrics
  - 4 statistical significance tests
  - six-dimensional weighted evaluation
  - five-level integrated classification

- **Stability testing.py**  
  Sensitivity-analysis and robustness-testing script.  
  This script implements:
  - threshold perturbation analysis
  - bootstrap confidence intervals
  - scenario-based comparison
  - stability assessment of the global passing rate

### Representative output files

- **Extra Trees Comprehensive Evaluation Report.xlsx**
- **Gradient Boosting Comprehensive Evaluation Report.xlsx**
- **Random Forest Comprehensive Evaluation Report.xlsx**

These files contain representative station-level summary outputs for the three ensemble-learning algorithms.

---

## Analytical workflow

The complete workflow used in the manuscript can be summarized as follows:

### Step 1. Data preparation
Hourly tide-gauge records were obtained from the University of Hawaii Sea Level Center (UHSLC).  
For each selected station, a continuous segment was extracted and used to construct the evaluation dataset.

### Step 2. Physical baseline construction
A physical tidal baseline was generated using the S_TIDE-based reconstruction strategy described in the manuscript and companion methodology.

### Step 3. Ensemble-learning correction
Residuals relative to the physical baseline were corrected using three tree-based ensemble-learning algorithms:
- Extra Trees
- Random Forest
- Gradient Boosting

### Step 4. Physical-model validity screening
Before any correction result was accepted as meaningful, the physical baseline was screened using:
- NSE
- R²

Stations failing the minimum baseline requirement were classified as **physical-model failure / cannot evaluate**.

### Step 5. Mathematical-artefact detection
Potential false improvement was screened using diagnostics of:
- peak suppression
- variance shrinkage / over-smoothing
- weak improvement in extremes
- imbalance between mid-range and extreme-value performance

### Step 6. Integrated performance evaluation
For stations passing the baseline requirement, corrected results were evaluated using:
- **12 performance metrics**
- **4 statistical significance tests**

The metrics were grouped into six evaluation dimensions:
- overall efficiency
- error precision
- correlation
- systematic bias
- extreme values
- relative error

### Step 7. Final classification
Each station was assigned to one of five categories:
- Genuine significant improvement
- Genuine moderate improvement
- Improvement with uncertainty
- Mathematical artefact
- No significant improvement

### Step 8. Sensitivity and robustness analysis
The stability of the headline passing rate was further assessed using:
- threshold perturbation
- scenario comparison
- bootstrap confidence intervals

---

## Input data structure

The full raw observational dataset is not redistributed in this repository because the source data are maintained by UHSLC and should be obtained from the official provider.

However, the analytical scripts assume station-level input tables containing, at minimum, the following fields:

- `Observed`
- `Physical`
- `ML_Prediction`

Where applicable, additional metadata such as station name or algorithm label may also be included.

---

## Output structure

The main evaluation script produces station-level summary results, including:

- physical-model status
- performance metrics
- statistical-test results
- artefact-detection results
- weighted dimension scores
- final classification outcome

The stability-testing script produces summary outputs such as:

- passing-rate changes under threshold perturbation
- bootstrap confidence intervals
- classification-transition statistics
- robustness summary tables

---

## Manuscript mapping

This repository corresponds to the methodological and robustness-analysis parts of the manuscript as follows:

- **Section 2.2.1**  
  Physical model assessment

- **Section 2.2.2**  
  Mathematical artefact assessment

- **Section 2.2.3**  
  Twelve performance metrics and four statistical significance tests

- **Section 2.2.4**  
  Integrated result assessment and five-level classification

- **Section 4.3**  
  Robustness / sensitivity analysis of the threshold framework and global passing rate

The three Excel summary files provide representative derived outputs corresponding to the station-level integrated evaluation results discussed in the Results and Discussion sections.

---

## Reproducibility statement

This repository is intended to support transparent peer review and reproducibility of the main evaluation framework reported in the manuscript. It provides the core analytical logic and representative result tables used to derive the principal conclusions.

Because the manuscript is currently under review, this repository is used to document the core workflow and support evaluation of the analytical framework. A finalized public archival release may be prepared after formal publication.

---

## Data availability

The original hourly tide-gauge observations used in this study are available from the University of Hawaii Sea Level Center (UHSLC):

**https://uhslc.soest.hawaii.edu/data**

This repository provides the analysis code and representative derived outputs needed to examine the core workflow reported in the manuscript.

---

## Notes

- This repository focuses on the **evaluation and robustness framework** rather than long-term storage of all raw station data.
- Users should refer to the manuscript for the full scientific background, methodological justification, and interpretation of results.
- File names may be further standardized in the final archival release.

---

## Contact

For questions regarding the analytical workflow or repository contents, please contact the corresponding author listed in the manuscript.
