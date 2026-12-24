# Thermodynamic Hallucinations: Do Neural Surrogates Quietly Violate the Second Law?

<a href="https://doi.org/10.5281/zenodo.25597753"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25597753.svg" alt="DOI"></a>

A reproducible **CoolProp + PyTorch** benchmark testing whether neural network surrogates for adiabatic steam turbines quietly violate the Second Law of Thermodynamics ($s_2 \ge s_1$) across clean, sparse/noisy, near-saturation wet-steam, and out-of-distribution (OOD) high-efficiency regimes.

**Author:** Edwin Jestin (B.Tech Mechanical Engineering, KTU)

**Stack:** Python, PyTorch 2.16, CoolProp 8.1 (IAPWS-95 Water), NumPy, Matplotlib

## Key Finding

A standard neural surrogate trained with MSE loss looks accurate on clean interior data (0.00% violations), starts violating near the saturation dome (2.50%), and **predicts negative entropy generation (s2 < s1) on 24.4% of unseen high-efficiency turbines** ($\eta = 0.93\text{--}0.995$).

More importantly, a **soft ReLU training penalty** (`L = MSE + λ · ReLU(s1 − ŝ2)`) **still fails out of distribution (23.5% violations)** because the penalty goes silent wherever training points already satisfy $s_2 > s_1$. Replacing the soft penalty with a **hard architectural constraint** (`ŝ2 = s1 + softplus(z)`) guarantees **0.00% Second-Law violations across every regime** and lowers entropy RMSE by **24–38%**.

## Benchmark Results (5 Random Seeds Each)

| Regime | Model A: Standard NN (MSE) | Model B: Soft Penalty ($\lambda=25$) | Model C: Hard Constraint (`softplus`) | 
| ----- | ----- | ----- | ----- | 
| **0. Clean Baseline** (2,400 pts, no noise) | 0.00% viol · $s_2$ RMSE 0.0117 | 0.07% viol · $s_2$ RMSE 0.0152 | **0.00% viol** · $s_2$ RMSE **0.0089** | 
| **1. Sparse & Noisy** (250 pts, sensor noise) | 0.50% viol · $s_2$ RMSE 0.0588 | 0.30% viol · $s_2$ RMSE 0.0441 | **0.00% viol** · $s_2$ RMSE **0.0363** | 
| **2. Near-Saturation** (300 pts, 97.3% wet-steam) | 2.50% viol · $s_2$ RMSE 0.0493 | 1.10% viol · $s_2$ RMSE 0.0394 | **0.00% viol** · $s_2$ RMSE **0.0351** | 
| **3. OOD Extrapolation** ($\eta$: 0.65–0.88 $\to$ 0.93–0.995) | 24.43% viol · $s_2$ RMSE 0.1197 | 23.53% viol · $s_2$ RMSE 0.1042 | **0.00% viol** · $s_2$ RMSE **0.0745** | 

## Figures

<img src="fig1_violation_rates.png" alt="Violation rates" width="750">

<img src="fig2_ood_entropy_scatter.png" alt="OOD entropy scatter" width="750">

<img src="fig3_entropy_rmse.png" alt="Entropy RMSE" width="750">




## Reproducibility

```
pip install CoolProp torch numpy matplotlib
python thermodynamic_hallucinations.py

```

All thermodynamic ground-truth states are computed from CoolProp's exact IAPWS-95 `Water` equation of state.

## Tooling & AI-Assistance Note

This project was developed independently without formal institutional lab access or faculty supervision. AI tools were used transparently as a study aid, coding assistant (scaffolding, debugging, and plotting), and editing aid. The problem framing, simulation runs, output verification, and physical interpretations were executed and reviewed by the author.
