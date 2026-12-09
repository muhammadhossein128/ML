# Least Squares Linear Regression: Analytical & Gradient-Based Optimization

**Author:** Seyyed Mohammad Hossein Mahjour  
**Course:** Graduate Machine Learning (Assignment 2: Linear Regression — Part B4)  
**University:** Shahid Bahonar University of Kerman (SBUK)  
**Instructor:** Dr. Mahdi Eftekhari  
**TA:** M. H. Shamsipoor  

This repository contains a modular, from-scratch Python implementation (NumPy-only) of **Least Squares Linear Regression** using the **Normal Equation**, **Batch Gradient Descent**, and **Incremental (Stochastic) Gradient Descent** on the house-price dataset[cite: 14, 15].

## Project Structure

```text
├── preprocessing.py                 # Design matrix construction, feature standardization, and parameter unscaling
├── linear_regression.py             # Cost function, normal equation solver, batch/incremental GD, and stopping criteria
├── experiments.py                   # Execution of all 7 Part B4 tasks, 20-seed statistical analysis, and plotting
├── run_all.py                       # Main entry point to reproduce all reported numbers, tables, and figures
├── batch_gd_convergence.png         # Generated log-scale convergence plot for Batch GD across learning rates
├── incremental_gd_sample_runs.png   # Generated log-scale trajectory plot for Incremental GD (seed=0 of 20 runs)
├── requirements.txt                 # Python package dependencies
├── .gitignore                       # Git ignore rules for Python environments and cache files
└── README.md                        # Project documentation