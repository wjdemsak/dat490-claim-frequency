# Automobile Insurance Claim Frequency

Sang Hoon Byeon and Sang In Byeon, DAT 490 Capstone, Arizona State University, Fall 2026

We look at how driver and vehicle characteristics relate to claim frequency in 677,991 French motor liability
policies (freMTPL2freq), with 2012 regional commuting and household income data added. We compare a Poisson GLM
with a random forest and Poisson gradient boosting, and check how claims and model accuracy vary across 22 regions.
On the test set, gradient boosting with region indicators did best (6.93% lower Poisson deviance than a constant
claim rate, vs. 6.58% for the random forest and 4.79% for the GLM).

- `code/` - data, EDA, modeling scripts and results. See [`code/README.md`](code/README.md) for how to run it.
- `overleaf/` - LaTeX source and figures for the final report
