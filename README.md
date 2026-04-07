# Hybrid Quantum–Classical Neural Network for EuroSAT Classification

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)
![PennyLane](https://img.shields.io/badge/PennyLane-Quantum%20ML-purple.svg)
![Dataset](https://img.shields.io/badge/Dataset-EuroSAT-green.svg)
![Task](https://img.shields.io/badge/Task-Multi--Class%20Classification-orange.svg)
![Optimization](https://img.shields.io/badge/Optimization-Multi--Objective-black.svg)

</div>

## Overview

This project studies **Hybrid Quantum–Classical Neural Networks (HQNNs)** for **EuroSAT satellite image classification**. The notebook explores how different **quantum circuit designs** affect model quality and efficiency when combined with a classical CNN backbone.

The main goal is to solve a **multi-objective optimization problem**: find hybrid architectures that achieve **high accuracy** while keeping both **classical computation** and **quantum complexity** low.

---

## Visual Summary

### Optimization Goal

```math
\max_{\mathcal{A},\theta} \; \mathrm{Accuracy}(\mathcal{A},\theta)
```

```math
\min_{\mathcal{A}} \; \mathrm{FLOPs}(\mathcal{A}), \; \mathrm{QuantumCost}(\mathcal{A})
```

Where:

* `\mathcal{A}` = hybrid architecture
* `\theta` = trainable parameters

### What is varied?

```text
Qubits        : 2, 3, 6
Embedding     : Angle, Amplitude
Gate          : CZ, CNOT
Layers        : 1, 2
Learning Rate : 1e-4, 3e-4
Batch Size    : 8, 16
```

### What is measured?

```text
- Accuracy
- Total FLOPs
- Quantum FLOPs
- Quantum Volume (QV)
- Number of parameters
```

---

## Architecture

### Classical part

* LeNet-5 style CNN backbone
* Roughly **2.95M–3.01M parameters**
* Handles the main feature extraction from EuroSAT images

### Quantum part

The notebook inserts a parameterized quantum circuit whose configuration is varied across experiments:

* different **numbers of qubits**
* different **embedding strategies**
* different **entangling gates**
* different **depths / layer counts**

---

## Dataset

**EuroSAT** is a land-use and land-cover satellite image dataset used for multi-class image classification.

This notebook treats the problem as a **10-class classification task**, where the model predicts the scene category from a satellite image.

---

## Results Snapshot

## Experimental Results

| Sol # | Qubits | Embedding | Gate | Layers |     LR | Batch |   Accuracy | Total FLOPs | Quantum FLOPs |   QV | Params |
| ----: | -----: | --------- | ---- | -----: | -----: | ----: | ---------: | ----------: | ------------: | ---: | -----: |
|     0 |      2 | Angle     | CZ   |      2 | 0.0001 |     8 | **94.17%** |      13.35M |          74.0 |  4.0 |  2.95M |
|     1 |      3 | Angle     | CZ   |      1 | 0.0003 |     8 |     56.25% |      13.35M |           0.0 |  8.0 |  2.95M |
|     2 |      6 | Amplitude | CNOT |      1 | 0.0001 |     8 |     50.00% |      13.47M |           0.0 | 32.0 |  3.01M |
|     3 |      2 | Angle     | CZ   |      2 | 0.0001 |    16 |     93.58% |      13.35M |          74.0 |  4.0 |  2.95M |
|     4 |      3 | Angle     | CZ   |      1 | 0.0003 |     8 |     56.25% |      13.35M |           0.0 |  8.0 |  2.95M |
|     5 |      3 | Angle     | CZ   |      1 | 0.0003 |     8 |     56.25% |      13.35M |           0.0 |  8.0 |  2.95M |
|     6 |      2 | Angle     | CZ   |      2 | 0.0001 |     8 | **94.17%** |      13.35M |          74.0 |  4.0 |  2.95M |
|     7 |      3 | Angle     | CZ   |      1 | 0.0003 |     8 |     56.25% |      13.35M |           0.0 |  8.0 |  2.95M |
|     8 |      6 | Amplitude | CNOT |      1 | 0.0001 |     8 |     50.00% |      13.47M |           0.0 | 32.0 |  3.01M |
|     9 |      3 | Angle     | CZ   |      1 | 0.0003 |     8 |     94.17% |      13.35M |          74.0 |  4.0 |  2.95M |

---

## Key Findings

### Best-performing region

The strongest solutions are obtained with:

* **2 qubits**
* **Angle embedding**
* **CZ gate**
* **2 layers**

These configurations reach about **94.17% accuracy** with:

* **13.35M total FLOPs**
* **74 quantum FLOPs**
* **QV = 4**
* **2.95M parameters**

### Weak-performing region

The weaker solutions use:

* **6 qubits**
* **Amplitude embedding**
* **CNOT gate**
* **1 layer**

These drop to **50.00% accuracy**, despite using:

* more qubits
* higher QV (**32**)
* slightly larger parameter count (**3.01M**)

---

## Solving the Optimization Problem

This notebook solves the optimization problem through **empirical design space exploration**.

Instead of optimizing a single metric, each candidate architecture is treated as a point in a **multi-objective space**:

```text
(Accuracy, Total FLOPs, Quantum FLOPs, QV, Params)
```

The goal is to identify architectures that are **not dominated** by others.

### Pareto-optimal intuition

A solution is **Pareto-optimal** if no other solution:

* achieves higher accuracy,
* while also using equal or lower cost.

In this notebook, the effective Pareto-favored region is the one containing the **2-qubit, 2-layer, Angle + CZ** architectures, because they:

* achieve the highest accuracy,
* keep FLOPs low,
* keep QV very small,
* avoid unnecessary circuit complexity.

### Interpretation

The optimization result suggests:

> **The best hybrid models are not the largest or most quantum-heavy ones.**

Instead, the best solutions lie in a **low-complexity quantum regime**, where a small quantum circuit complements the classical CNN without overwhelming learning.

---

## Takeaways

* **More qubits do not automatically improve performance**
* **Higher quantum complexity can hurt training**
* **Shallow, compact quantum circuits performed best**
* **Angle embedding was more effective than amplitude embedding in these runs**
* The best trade-off was achieved with **simple quantum designs**

---

## Suggested Visuals for GitHub

You can place generated figures in a `figures/` folder and embed them like this:

```md
## Pareto Front
![Pareto Front](figures/pareto_front.png)

## Accuracy vs Quantum Volume
![Accuracy vs QV](figures/accuracy_vs_qv.png)

## Accuracy vs FLOPs
![Accuracy vs FLOPs](figures/accuracy_vs_flops.png)

## Architecture Diagram
![HQNN Diagram](figures/hqnn_architecture.png)
```

A good set of visuals would be:

1. **Pipeline diagram**: EuroSAT image → CNN → quantum layer → classifier
2. **Pareto front plot**
3. **Accuracy vs QV scatter plot**
4. **Accuracy vs FLOPs scatter plot**

---

## Repository Structure

```text
.
├── Hybrid_Model_EuroStar.ipynb
├── README.md
├── figures/
│   ├── pareto_front.png
│   ├── accuracy_vs_qv.png
│   ├── accuracy_vs_flops.png
│   └── hqnn_architecture.png
└── requirements.txt
```

---

## Installation

```bash
pip install torch torchvision pennylane numpy matplotlib jupyter
```

---

## Usage

Run the notebook with:

```bash
jupyter notebook Hybrid_Model_EuroStar.ipynb
```

---

## Future Work

* evaluate on additional datasets
* include transpiled circuit gate counts
* add noise-aware quantum simulation
* compare against purely classical baselines more explicitly
* extend the search with **NSGA-II** or other evolutionary multi-objective optimizers

---

## Citation

If you use this repository, please cite the notebook/project appropriately.

```bibtex
@misc{hqnn_eurosat_project,
  title={Hybrid Quantum--Classical Neural Network for EuroSAT Classification},
  author={Your Name},
  year={2026}
}
```

---

## One-Sentence Summary

This project shows that for EuroSAT classification, the best hybrid quantum–classical models arise from **small, carefully designed quantum circuits**, not from maximizing quantum complexity.
