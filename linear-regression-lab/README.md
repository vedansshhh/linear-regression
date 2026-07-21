# 📉 Linear Regression Lab — Regression & Classification with Closed-Form, SGD, and scikit-learn

[![JAX](https://img.shields.io/badge/JAX-autodiff-blue.svg?logo=jax)](https://jax.readthedocs.io/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-LinearRegression-orange.svg?logo=scikitlearn)](https://scikit-learn.org/) [![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg?logo=jupyter)](https://jupyter.org/)

A lab applying linear regression to both a regression task (house price prediction) and a classification task (MNIST digit classification), comparing the closed-form solution against mini-batch SGD (via JAX autodiff) and scikit-learn. Companion lab to *Machine Learning Fundamentals: A Concise Introduction* by H. Jiang (Cambridge University Press).

> **Status:** Reference / study notebook. The worked examples (2.1–2.2) are implemented; the exercises (Problems 2.1–2.3) are left as open problems for further practice and are not yet solved in this notebook.

## 📖 Contents

### I. Linear Regression for Regression
**Example 2.1** — Predicting house prices on the **Boston House** dataset:
- Closed-form solution (normal equation, Eq. 6.9 in the textbook)
- Mini-batch SGD using `jax.grad()`, with multiple experiments varying learning rate, batch size, and annealing — including one deliberately unstable run (overly large learning rate) to illustrate non-convergence
- Comparison against scikit-learn's `LinearRegression`

### II. Linear Regression for Classification
**Example 2.2** — Using linear regression as a binary classifier on MNIST digits '3' and '8':
- Closed-form solution and scikit-learn implementation
- Mini-batch SGD, with learning-curve monitoring (loss, training accuracy, test accuracy) comparing large vs. small batch sizes and their effect on convergence speed/quality

### Exercises (not yet completed)
- **Problem 2.1**: Redo Example 2.1 using only the first 8 (of 13) Boston House features; compare results.
- **Problem 2.2**: Apply the Example 2.2 approach to classify MNIST digits '1' and '7' using both closed-form and SGD.
- **Problem 2.3**: Redo the Problem 2.2 classification task using scikit-learn's linear regression.

## 📁 Repository Structure

```
linear-regression-lab/
│
├── README.md
└── notebooks/
    └── Project2_Linear_Regression_W26.ipynb
```

## 🚀 Running

Designed for Google Colab (uses `!gdown` to fetch the Boston House and MNIST datasets from Google Drive).

```bash
pip install jax jaxlib scikit-learn python_mnist pandas matplotlib numpy
jupyter notebook notebooks/Project2_Linear_Regression_W26.ipynb
```

## 📚 Reference

H. Jiang, *Machine Learning Fundamentals: A Concise Introduction*, Cambridge University Press. Lab designed to accompany Section 6.1–6.2 (Linear Regression) of the textbook.

## 👨‍💻 Author

**Vedansh Patel**
