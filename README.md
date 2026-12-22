# consensus-gate-simulation

Reproducible Monte Carlo analysis for the manuscript
"Consensus-Gated Dual-LLM Validation for False-Positive Control in REST API Security Testing: A Formal and Simulation Analysis"
by Ghulam Abu Bakar and Shafa'at Ali Sheikh (NUST, Pakistan).

## What it does
Simulates an AND/OR consensus gate over two LLM judges with controlled error
correlation, and reports false discovery rate (FDR), recall and F1.
It reproduces Tables 1 and 2 of the manuscript.

## Requirements
Python 3.9+, numpy, scipy

    pip install numpy scipy

## Run

    python gate_simulation.py

Fixed random seed: 20261220. Runtime is a few minutes.

## Important
Parameters (false-alarm 0.30, recall 0.85, prevalence 0.40) are illustrative.
They are not measured from real LLM output. The script is a model of the gate,
not an evaluation of any LLM.

## License
MIT
