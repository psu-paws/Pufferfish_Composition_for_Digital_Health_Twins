# a(b) curve for the "has diabetes?" secret under a Bayesian-network prior

This repository computes the a(b)-influence curve from *Composition for Pufferfish Privacy* (Bai et al., VLDB 2026) on real health data from the U.S. National Health and Nutrition Examination Survey (NHANES), as a first step to try applying a composable Pufferfish mechanism.

## Setup

The code runs in a conda environment called `pufferfish-twin`, which you create and activate with these commands:

```
conda env create -f environment.yml
conda activate pufferfish-twin
```

## How to run

Run the three steps from the repository root. Once the data is downloaded, the whole pipeline takes about 15 seconds.

```
PYTHONPATH=. python -m twin.data.download       # step 1: download the NHANES files
PYTHONPATH=. python -m twin.data.preprocess     # step 2: build the cohort
PYTHONPATH=. python -m twin.influence.bn_prior  # step 3: fit the network, compute a(b), and plot it
```

## What each step does

### Step 1: Download the data (`twin/data/download.py`)

This step downloads nine data files from the NHANES 2017–March 2020 release into `data/raw/`. NHANES publishes each part of the survey as a separate file, and every file has one row per participant, linked across files by the participant ID `SEQN`.

| File | Survey part | Variables this repository uses |
|---|---|---|
| `P_DEMO` | Demographics | age, sex, race/ethnicity, income-to-poverty ratio |
| `P_BMX` | Body measurements | height, weight, BMI, waist circumference |
| `P_BPXO` | Blood pressure, measured with an automatic cuff | three systolic and three diastolic readings |
| `P_TCHOL` | Lab test: total cholesterol | total cholesterol |
| `P_HDL` | Lab test: HDL ("good") cholesterol | HDL cholesterol |
| `P_TRIGLY` | Lab test: triglycerides (fasting participants only) | triglycerides |
| `P_GHB` | Lab test: glycohemoglobin | HbA1c |
| `P_GLU` | Lab test: fasting plasma glucose (fasting participants only) | fasting glucose and the survey weight for the fasting subsample |
| `P_DIQ` | Diabetes questionnaire | DIQ010, which asks whether a doctor has ever said the person has diabetes |

The script checks that each downloaded file is a valid SAS transport file. It also records the URL, size and SHA-256 checksum of every file in `data/raw/MANIFEST.json`.

### Step 2: Build the cohort (`twin/data/preprocess.py`)

This step merges the nine files and selects the people who enter the analysis. A person is kept if they are at least 20 years old, belong to the fasting subsample (survey weight above zero), answered the diabetes question, and have no missing values in any of the 16 entries. The resulting cohort has 2,898 people, and 627 of them have diabetes. After the survey weights are applied, diabetes prevalence is 15.6%.

The script defines the secret as follows: a person has diabetes if a doctor diagnosed it (DIQ010 = 1), if their HbA1c is at least 6.5%, or if their fasting glucose is at least 126 mg/dL. These are the standard clinical criteria. The 16 entries are age, sex, race/ethnicity, income-to-poverty ratio, height, weight, BMI, waist, systolic blood pressure, diastolic blood pressure, total cholesterol, HDL cholesterol, triglycerides, HbA1c, fasting glucose and DIQ010. The script averages the three blood pressure readings for each person.

The script also corrects a quirk of the pandas file reader, which reads stored zeros as a tiny number near 5e-79. Without the correction, people whose survey weight is zero would wrongly pass the "weight above zero" filter.

All values stay continuous in this step. The cohort is saved to `data/processed/cohort.parquet`, and a summary report is written to `results/cohort_report.md`.

### Step 3: Fit a Bayesian network and compute a(b) (`twin/influence/bn_prior.py`)

**Binning.** The mechanism is assumed to release each entry as one of a small number of bins, so the script first converts every continuous entry into bins. The bin rules are in `configs/bins_fine.yaml`, and `twin/data/bins.py` applies them. Each continuous entry is split into 8 bins with equal population weight. The HbA1c bins have an extra edge at 6.5 and the glucose bins have an extra edge at 126, so that a bin boundary falls exactly at each diabetes cutoff. Sex, race/ethnicity and DIQ010 keep their own categories.

**Entries that must be in H.** DIQ010, HbA1c and fasting glucose each have a bin that proves diabetes by definition. If one of them were in L, that entry alone would reveal the secret, and a(b) would be infinite. The script therefore always places these three entries in H. Consequently, a(1) and a(2) are infinite. The other 13 entries can go in either set, which gives 2¹³ = 8,192 possible choices of H.

**The prior.** The script models how the 13 free entries are distributed, separately for people with and without diabetes, as a tree-augmented naive Bayes network. In this network the diabetes status is a parent of every entry, and the entries are additionally linked to each other in a tree. The tree comes from the data: the script connects the pairs of entries that are most strongly related once diabetes status is known (for example, weight, waist and BMI end up linked). Every probability table is smoothed with a pseudo-count α per cell, so that no combination of bins has probability zero. The script fits four models (α = 0.1, 1 and 10, and plain naive Bayes without the tree) and compares them by their 5-fold held-out log-likelihood. The model with α = 1 fits best and is the one that is plotted.

**Computing a(b).** For a given set L, the script computes a†(L): the largest absolute log-ratio between the probability of a bin combination of L among people with diabetes and among people without it. Enumerating all bin combinations is impossible, because 13 entries have about 10¹¹ combinations. Instead, the script sums out the entries in H and then finds the largest log-ratio over the entries in L by dynamic programming on the network. This computation is exact, and a test compares it against brute-force enumeration on a small network. The script then sets a(b) to the smallest a†(L) over all allowed H with at most b entries. The helper functions for this step and for the plot are in `twin/influence/curve.py`.

## Outputs

Step 3 writes these files to `results/bn/`:

- `ab_bn.png` and `ab_bn.pdf` show the a(b) curve for the network with α = 1. The y-axis is broken, and the band at the top marks the values of b where a(b) is infinite.
- `ab_curves.csv` lists a(b) and the set L that attains it, for every model.
- `a_dagger_all.csv` lists a†(L) for all 8,192 choices of H, for every model.
- `budgets.csv` applies the paper's privacy accounting. For a total budget B, the per-disclosure budget is the largest value of (B − a(b))/b over all b, and the file compares it with group differential privacy for B = 0.5, 1, 2, 4 and 8.
- `summary.json` records the learned tree and the held-out log-likelihood of each model.

## Result

The table shows the a(b) curve for the network with α = 1.

| b | 1–2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a(b) | ∞ | 14.87 | 12.59 | 9.93 | 7.95 | 5.99 | 5.08 | 3.85 | 2.92 | 2.24 | 1.45 | 0.81 | 0.43 | 0.13 | 0 |

The curve is finite for every b from 3 to 16, but it falls slowly. As a result, the paper's recipe allows almost no more budget than group differential privacy: it allows the same budget at B = 2, 1.03 times as much at B = 4, and 1.11 times as much at B = 8.

The smoothing choice matters only for small b. For b of 9 or more, the curve changes little across α. For small b, the curve depends strongly on α; for example, a(3) is 23.7 when α = 0.1 and 11.1 when α = 10. At small b the worst case is a rare combination of many entries, whose probability is set mostly by the smoothing.

## Repository layout

- `twin/`, `configs/` and `tests/` contain the pipeline described above.
- `data/` holds the downloaded and processed data. Git ignores this folder.
- `results/` holds the outputs of the pipeline.
- `composition-for-pufferfish/` is a git submodule with the paper's own code. The pipeline does not use it.
- `bak/` archives earlier exploration that is no longer maintained. It contains the original proposal (`plan.txt`), the plan derived from it (`PLAN.md`), the a(b) curve computed directly from the survey rows, the smoothing and minimum-cell-size variants, and their code and tests.
