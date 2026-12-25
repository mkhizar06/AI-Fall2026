# CS 414 Artificial Intelligence – Fall 2026

Coursework by Mohammad Khizar.

## Overview

This repository brings together three pieces of work covering two core areas of AI: **learning from data** and **solving problems under constraints**. The learning algorithms and the search solver are implemented directly in Python rather than taken from machine learning or solver libraries.

| Part | Problem | Technique | Headline result |
|---|---|---|---|
| [Water potability](BinaryClassification) | Is a water sample safe to drink? | Linear classifier, batch gradient descent | 54.1% best test accuracy |
| [Flood prediction](LinearRegression) | Will a flood occur? | 3-layer neural network | 80.3% test accuracy |
| [Exam datesheet](Project) | When and where is each exam held? | CSP with backtracking and AC-3 | 55 papers scheduled, 0 violations |

## Repository structure

```
AI-Fall2026/
├── BinaryClassification/
│   ├── water_potability.py
│   ├── water_potability.csv
│   ├── results_table.csv
│   └── Final_Report.docx
├── LinearRegression/
│   ├── flood_nn.py
│   ├── flood_dataset_classification.csv
│   └── Report.pdf
└── Project/
    ├── datesheet_generator.py
    ├── datesheet.csv
    └── Exam Datesheet Generation ... Project Report.docx
```

## Getting started

```bash
git clone https://github.com/mkhizar06/AI-Fall2026.git
cd AI-Fall2026
pip install numpy pandas matplotlib openpyxl
```

`openpyxl` is only needed for the Excel datesheet. Run each script from inside its own folder.

---

## 1. Water potability classification

**Goal:** classify water samples as potable or not from chemical measurements (3,276 samples).

**Pipeline**

1. Split the data 80/20, preserving the class proportions.
2. Fill missing values with training-set medians, then standardise using training-set statistics.
3. Train on 3, 5 and 7 features. The first three are Chloramines, Organic carbon and Turbidity; the next are Hardness, Solids, Conductivity and Trihalomethanes.
4. Compare three losses: 0-1 (trained with a perceptron surrogate, since 0-1 loss has no useful gradient), hinge and logistic.

Settings: learning rate 0.001, 1000 epochs, random seed 42.

```bash
cd BinaryClassification
python water_potability.py
```

The script also accepts `--csv` and `--out`. It writes `results.csv` and loss plots to `results/`.

**Test accuracy**

| Features | 0-1 (surrogate) | Hinge | Logistic |
|---|---|---|---|
| 3 | 53.0% | **54.1%** | 52.6% |
| 5 | 46.5% | 46.8% | 46.2% |
| 7 | 46.8% | 46.7% | 46.7% |

**Interpretation:** every configuration scores below the roughly 61% obtained by always predicting "not potable". Adding features did not help. A linear model with these settings does not separate the classes usefully.

---

## 2. Flood prediction neural network

**Goal:** predict whether a flood occurs (6,237 records, about 67% floods).

**Inputs:** Rainfall, Elevation, Slope, distance, time and Latitude. `Disaster Type` is excluded because it leaks the label.

**Architecture:** 6 → 8 → 4 → 1, sigmoid activations, cross-entropy loss.

**Pipeline**

1. Apply a log transform to the skewed Rainfall and distance columns.
2. Split 70/15/15 into training, validation and test sets.
3. Standardise using training-set statistics.
4. Train with forward and backward propagation.

**Experiments:** batch against stochastic gradient descent, four learning rates for each, L2 regularisation, early stopping and longer training.

```bash
cd LinearRegression
python flood_nn.py
```

The script writes result tables (CSV) and loss plots (PNG) to the current folder.

**Learning-rate results (test accuracy)**

| Method | Learning rates | Test accuracy |
|---|---|---|
| Batch, 100 epochs | 0.01, 0.1, 0.5 | 68.2% each |
| Batch, 100 epochs | 2.0 | 78.6% |
| Stochastic, 30 epochs | 0.001, 0.01, 0.05, 0.2 | 77.7%, 78.6%, 79.3%, 80.3% |

**Interpretation**

- Batch gradient descent underfits at small learning rates, staying at the majority-class level.
- A larger learning rate and more epochs help: α = 2 with 1000 epochs reaches 79.8%.
- The best setting shows almost no gap between training and validation accuracy, so there is little sign of overfitting. L2 regularisation and early stopping did not improve test accuracy.

Dataset: [Flood Prediction on Kaggle](https://www.kaggle.com/datasets/vijayaragulvr/flood-prediction)

---

## 3. Exam datesheet generator

**Goal:** produce a clash-free terminal exam datesheet for the Department of Computer Science.

**Model**

- **Variables:** 55 exam papers.
- **Domain:** 60 combinations of 10 weekdays (28 December 2026 to 8 January 2027), 2 slots and 3 rooms (201, 217, 235).

**Constraints**

1. No two papers share a room in the same slot.
2. Papers for the same semester group fall on different days.
3. Regular and Self Support sections of a paired course sit at the same time in different rooms.
4. Repeater papers do not share a slot with papers of the students' current semesters.

**Solver**

- AC-3 removes inconsistent values before search and after each assignment.
- Most-constrained-variable (with degree tie-break) chooses the next paper.
- Least-constraining-value orders the choices.
- Random restarts apply if a search exceeds its node limit.
- A separate check verifies the final schedule.

```bash
cd Project
python datesheet_generator.py            # default schedule
python datesheet_generator.py --seed 7   # an alternative schedule
```

Outputs `datesheet.csv`, `datesheet.txt` and `datesheet.xlsx`. With the default seed, it found a valid schedule with no backtracking in under a second on the test machine.
