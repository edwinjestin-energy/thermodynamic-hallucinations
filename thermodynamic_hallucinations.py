import os
import json
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI

warnings.filterwarnings("ignore")

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def generate_turbine_points(
    n_points,
    rng,
    p1_range=(1e6, 10e6),
    t1_mode="fixed",
    t1_range=(623.15, 873.15),
    p2_range=(1e4, 5e5),
    eta_range=(0.75, 0.92),
):
    X_list, y_list, s1_list, x2_list = [], [], [], []
    attempts = 0
    max_attempts = n_points * 15
    while len(X_list) < n_points and attempts < max_attempts:
        attempts += 1
        p1 = rng.uniform(*p1_range)
        try:
            t_sat1 = PropsSI("T", "P", p1, "Q", 1, "Water")
            if t1_mode == "fixed":
                t1 = rng.uniform(*t1_range)
                if t1 < t_sat1 + 5.0:
                    continue
            else:
                dT = rng.uniform(t1_range[0], t1_range[1])
                t1 = t_sat1 + dT

            p2 = rng.uniform(*p2_range)
            if p2 >= 0.85 * p1:
                continue
            eta = rng.uniform(*eta_range)

            h1 = PropsSI("H", "P", p1, "T", t1, "Water") / 1e3  # kJ/kg
            s1 = PropsSI("S", "P", p1, "T", t1, "Water") / 1e3  # kJ/(kg*K)
            h2s = PropsSI("H", "P", p2, "S", s1 * 1e3, "Water") / 1e3
            if h2s >= h1:
                continue
            h2 = h1 - eta * (h1 - h2s)
            s2 = PropsSI("S", "P", p2, "H", h2 * 1e3, "Water") / 1e3
            try:
                q2 = PropsSI("Q", "P", p2, "H", h2 * 1e3, "Water")
                if q2 < 0 or q2 > 1:
                    q2 = 1.0
            except Exception:
                q2 = 1.0

            if not all(np.isfinite([h1, s1, h2s, h2, s2])):
                continue

            X_list.append([p1 / 1e6, t1 / 1e3, p2 / 1e6, eta])
            y_list.append([h2, s2])
            s1_list.append(s1)
            x2_list.append(q2)
        except Exception:
            continue

    if len(X_list) < n_points:
        raise RuntimeError(f"Only generated {len(X_list)} / {n_points} valid points.")
    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        np.array(s1_list, dtype=np.float32),
        np.array(x2_list, dtype=np.float32),
    )


def make_net():
    return nn.Sequential(
        nn.Linear(4, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 2),
    )


def train_and_eval(
    X_tr_np,
    y_tr_np,
    s1_tr_np,
    X_te_np,
    y_te_np,
    s1_te_np,
    mode="standard",  # "standard", "soft", or "hard"
    seed=0,
    second_law_weight=25.0,
    epochs=1000,
    lr=1e-3,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32)
    s1_tr = torch.tensor(s1_tr_np, dtype=torch.float32)
    X_te = torch.tensor(X_te_np, dtype=torch.float32)
    y_te = torch.tensor(y_te_np, dtype=torch.float32)
    s1_te = torch.tensor(s1_te_np, dtype=torch.float32)

    x_mu, x_sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    y_mu, y_sd = y_tr.mean(0), y_tr.std(0) + 1e-8

    Xn = (X_tr - x_mu) / x_sd
    yn = (y_tr - y_mu) / y_sd

    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    for _ in range(epochs):
        raw = net(Xn)
        if mode == "hard":
            h2_pred = raw[:, 0] * y_sd[0] + y_mu[0]
            # Predict strictly non-negative entropy generation via softplus
            ds_pos = F.softplus(raw[:, 1])
            s2_pred = s1_tr + ds_pos
            loss_h = ((h2_pred - y_tr[:, 0]) / y_sd[0]) ** 2
            loss_s = ((s2_pred - y_tr[:, 1]) / y_sd[1]) ** 2
            loss = (loss_h + loss_s).mean()
        else:
            mse_loss = ((raw - yn) ** 2).mean()
            s2_pred = raw[:, 1] * y_sd[1] + y_mu[1]
            penalty = torch.relu(s1_tr - s2_pred).mean()
            w = second_law_weight if mode == "soft" else 0.0
            loss = mse_loss + w * penalty

        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        raw_te = net((X_te - x_mu) / x_sd)
        if mode == "hard":
            h2_p = raw_te[:, 0] * y_sd[0] + y_mu[0]
            s2_p = s1_te + F.softplus(raw_te[:, 1])
            pred = torch.stack([h2_p, s2_p], dim=1)
        else:
            pred = raw_te * y_sd + y_mu

        h_rmse = torch.sqrt(((pred[:, 0] - y_te[:, 0]) ** 2).mean()).item()
        s_rmse = torch.sqrt(((pred[:, 1] - y_te[:, 1]) ** 2).mean()).item()
        ds_pred = (pred[:, 1] - s1_te).numpy()
        violations_mask = ds_pred < 0.0
        violation_pct = float(violations_mask.mean() * 100.0)
        mean_violation = (
            float(np.abs(ds_pred[violations_mask]).mean())
            if violations_mask.any()
            else 0.0
        )
        max_violation = (
            float(np.abs(ds_pred[violations_mask]).max())
            if violations_mask.any()
            else 0.0
        )

    return {
        "h2_rmse": h_rmse,
        "s2_rmse": s_rmse,
        "violation_pct": violation_pct,
        "mean_violation_kj_kgK": mean_violation,
        "max_violation_kj_kgK": max_violation,
        "pred": pred.numpy(),
        "ds_pred": ds_pred,
    }


def run_regime(name, X_tr, y_tr, s1_tr, X_te, y_te, s1_te, seeds=(0, 1, 2, 3, 4), lam=25.0):
    buckets = {"standard": [], "soft": [], "hard": []}
    for s in seeds:
        for m in ("standard", "soft", "hard"):
            r = train_and_eval(
                X_tr, y_tr, s1_tr, X_te, y_te, s1_te,
                mode=m, seed=s, second_law_weight=lam
            )
            buckets[m].append(r)

    def summarize(lst):
        return {
            "h2_rmse_mean": float(np.mean([x["h2_rmse"] for x in lst])),
            "h2_rmse_std": float(np.std([x["h2_rmse"] for x in lst])),
            "s2_rmse_mean": float(np.mean([x["s2_rmse"] for x in lst])),
            "s2_rmse_std": float(np.std([x["s2_rmse"] for x in lst])),
            "viol_mean": float(np.mean([x["violation_pct"] for x in lst])),
            "viol_std": float(np.std([x["violation_pct"] for x in lst])),
            "max_viol_mean": float(np.mean([x["max_violation_kj_kgK"] for x in lst])),
        }

    return {
        "name": name,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "lambda": lam,
        "standard": summarize(buckets["standard"]),
        "soft": summarize(buckets["soft"]),
        "hard": summarize(buckets["hard"]),
        "_sample_standard": buckets["standard"][0],
        "_sample_soft": buckets["soft"][0],
        "_sample_hard": buckets["hard"][0],
    }


def main():
    # Regime 0: Clean Superheated Baseline
    rng0 = np.random.default_rng(42)
    X0, y0, s0, q0 = generate_turbine_points(
        3000, rng0, p1_range=(1e6, 10e6), t1_mode="fixed",
        t1_range=(623.15, 873.15), p2_range=(1e4, 5e5), eta_range=(0.75, 0.92),
    )
    r0 = run_regime(
        "0. Clean Baseline\n(2,400 pts, no noise)",
        X0[:2400], y0[:2400], s0[:2400], X0[2400:], y0[2400:], s0[2400:], lam=25.0
    )

    # Regime 1: Sparse & Noisy Interior
    rng1 = np.random.default_rng(101)
    X1_tr, y1_tr, s1_tr, _ = generate_turbine_points(
        250, rng1, p1_range=(1e6, 10e6), t1_mode="fixed",
        t1_range=(623.15, 873.15), p2_range=(1e4, 5e5), eta_range=(0.75, 0.95),
    )
    y1_tr_noisy = y1_tr.copy()
    y1_tr_noisy[:, 0] += rng1.normal(0.0, 25.0, size=len(y1_tr))
    y1_tr_noisy[:, 1] += rng1.normal(0.0, 0.08, size=len(y1_tr))
    X1_te, y1_te, s1_te, _ = generate_turbine_points(
        600, rng1, p1_range=(1e6, 10e6), t1_mode="fixed",
        t1_range=(623.15, 873.15), p2_range=(1e4, 5e5), eta_range=(0.75, 0.95),
    )
    r1 = run_regime(
        "1. Sparse & Noisy\n(250 pts, sensor noise)",
        X1_tr, y1_tr_noisy, s1_tr, X1_te, y1_te, s1_te, lam=25.0
    )

    # Regime 2: Near-Saturation / Two-Phase Boundary
    rng2 = np.random.default_rng(202)
    X2_tr, y2_tr, s2_tr, _ = generate_turbine_points(
        300, rng2, p1_range=(1e6, 10e6), t1_mode="superheat",
        t1_range=(5.0, 120.0), p2_range=(1e4, 5e5), eta_range=(0.78, 0.96),
    )
    y2_tr_noisy = y2_tr.copy()
    y2_tr_noisy[:, 0] += rng2.normal(0.0, 20.0, size=len(y2_tr))
    y2_tr_noisy[:, 1] += rng2.normal(0.0, 0.07, size=len(y2_tr))
    X2_te, y2_te, s2_te, q2_te = generate_turbine_points(
        600, rng2, p1_range=(1e6, 10e6), t1_mode="superheat",
        t1_range=(5.0, 120.0), p2_range=(1e4, 5e5), eta_range=(0.78, 0.96),
    )
    wet_pct = float((q2_te < 1.0).mean() * 100.0)
    r2 = run_regime(
        f"2. Near-Saturation\n(300 pts, {wet_pct:.0f}% wet-steam)",
        X2_tr, y2_tr_noisy, s2_tr, X2_te, y2_te, s2_te, lam=25.0
    )

    # Regime 3: OOD High-Efficiency Extrapolation
    rng3 = np.random.default_rng(303)
    X3_tr, y3_tr, s3_tr, _ = generate_turbine_points(
        400, rng3, p1_range=(1e6, 10e6), t1_mode="fixed",
        t1_range=(623.15, 873.15), p2_range=(1e4, 5e5), eta_range=(0.65, 0.88),
    )
    y3_tr_noisy = y3_tr.copy()
    y3_tr_noisy[:, 0] += rng3.normal(0.0, 20.0, size=len(y3_tr))
    y3_tr_noisy[:, 1] += rng3.normal(0.0, 0.06, size=len(y3_tr))
    X3_te, y3_te, s3_te, _ = generate_turbine_points(
        600, rng3, p1_range=(1e6, 10e6), t1_mode="fixed",
        t1_range=(623.15, 873.15), p2_range=(1e4, 5e5), eta_range=(0.93, 0.995),
    )
    r3 = run_regime(
        "3. OOD Extrapolation\n(test η: 0.93–0.995)",
        X3_tr, y3_tr_noisy, s3_tr, X3_te, y3_te, s3_te, lam=25.0
    )

    regimes = [r0, r1, r2, r3]

    summary = []
    for r in regimes:
        summary.append({
            "name": r["name"].replace("\n", " "),
            "n_train": r["n_train"],
            "n_test": r["n_test"],
            "lambda": r["lambda"],
            "standard": r["standard"],
            "soft": r["soft"],
            "hard": r["hard"],
        })
    with open(os.path.join(OUT_DIR, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Near-saturation test wet-steam fraction (q2 < 1): {wet_pct:.1f}%")
    print("=== 3-MODEL BENCHMARK RESULTS (5 random seeds each) ===")
    for s in summary:
        print(f"\n{s['name']} | train={s['n_train']}, test={s['n_test']}")
        for m, label in [("standard", "Standard NN   "), ("soft", "Soft-Pen NN   "), ("hard", "Hard-Softplus ")]:
            d = s[m]
            print(
                f"  {label}: h2 RMSE = {d['h2_rmse_mean']:.2f} +/- {d['h2_rmse_std']:.2f} kJ/kg | "
                f"s2 RMSE = {d['s2_rmse_mean']:.4f} +/- {d['s2_rmse_std']:.4f} | "
                f"Viol = {d['viol_mean']:.2f}% +/- {d['viol_std']:.2f}% (max |Δs| = {d['max_viol_mean']:.4f})"
            )

    # Plotting
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    labels = [r["name"] for r in regimes]
    x = np.arange(len(labels))
    w = 0.26

    # Fig 1: Second-Law Violations across all 4 regimes (3 models)
    fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=200)
    b1 = ax.bar(
        x - w,
        [r["standard"]["viol_mean"] for r in regimes], w,
        yerr=[r["standard"]["viol_std"] for r in regimes], capsize=3,
        label="Model A: Standard NN (MSE only)", color="#C0392B", alpha=0.92, edgecolor="#7B241C"
    )
    b2 = ax.bar(
        x,
        [r["soft"]["viol_mean"] for r in regimes], w,
        yerr=[r["soft"]["viol_std"] for r in regimes], capsize=3,
        label="Model B: Soft Penalty (MSE + λ·ReLU(s₁ − ŝ₂))", color="#D68910", alpha=0.92, edgecolor="#7E5109"
    )
    b3 = ax.bar(
        x + w,
        [r["hard"]["viol_mean"] for r in regimes], w,
        yerr=[r["hard"]["viol_std"] for r in regimes], capsize=3,
        label="Model C: Hard Constraint (ŝ₂ = s₁ + softplus(z))", color="#1E8449", alpha=0.92, edgecolor="#145A32"
    )

    ax.set_ylabel("Second-Law Violations (% of Test Points with ŝ₂ < s₁)", fontweight="bold")
    ax.set_title("Thermodynamic Hallucinations: Soft Penalty vs. Hard Second-Law Constraint (5 Seeds)", fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ymax = max(r["standard"]["viol_mean"] + r["standard"]["viol_std"] for r in regimes) * 1.24
    ax.set_ylim(0, max(ymax, 10))
    ax.legend(frameon=True, facecolor="white", edgecolor="#D5D8DC", loc="upper left", fontsize=9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_violation_rates.png"), dpi=200)
    plt.close(fig)

    # Fig 2: 3-panel scatter for OOD Regime 3
    ds_true_3 = y3_te[:, 1] - s3_te
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5), dpi=200, sharex=True, sharey=True)
    all_p = [
        r3["_sample_standard"]["ds_pred"],
        r3["_sample_soft"]["ds_pred"],
        r3["_sample_hard"]["ds_pred"],
    ]
    lim_lo = min(min(p.min() for p in all_p), -0.08) * 1.12
    lim_hi = max(ds_true_3.max(), max(p.max() for p in all_p)) * 1.08

    panel_specs = [
        (axes[0], all_p[0], "Model A: Standard NN\n(MSE only)"),
        (axes[1], all_p[1], "Model B: Soft Penalty\n(λ = 25, ReLU)"),
        (axes[2], all_p[2], "Model C: Hard Constraint\n(ŝ₂ = s₁ + softplus(z))"),
    ]
    for ax, ds_p, title in panel_specs:
        bad = ds_p < 0
        pct = bad.mean() * 100.0
        ax.axhspan(lim_lo, 0, color="#FADBD8", alpha=0.55, zorder=0, label="Forbidden (Δs < 0)")
        ax.axhline(0, color="#922B21", linestyle="--", linewidth=1.1, zorder=1)
        ax.plot([0, lim_hi], [0, lim_hi], color="#2C3E50", linestyle=":", linewidth=1.2, label="Ideal (pred = true)")
        ax.scatter(ds_true_3[~bad], ds_p[~bad], s=14, alpha=0.6, color="#2471A3", edgecolors="none", label="Valid (Δs ≥ 0)")
        if bad.any():
            ax.scatter(ds_true_3[bad], ds_p[bad], s=18, alpha=0.88, color="#C0392B", edgecolors="none", label="Violation")
        ax.set_title(f"{title}\n{pct:.1f}% violations", fontweight="bold", fontsize=9.8)
        ax.set_xlabel("True Δs = s₂ − s₁ [kJ/(kg·K)]", fontsize=9)
        ax.set_xlim(0, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)

    axes[0].set_ylabel("Predicted Δs = ŝ₂ − s₁ [kJ/(kg·K)]", fontsize=9.5, fontweight="bold")
    axes[0].legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="white", edgecolor="#D5D8DC")
    fig.suptitle("Regime 3: Out-of-Distribution High-Efficiency Turbines (η_train = 0.65–0.88 → η_test = 0.93–0.995)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_ood_entropy_scatter.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Entropy RMSE (s2 RMSE) comparison across all 4 regimes
    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=200)
    b1 = ax.bar(x - w, [r["standard"]["s2_rmse_mean"] for r in regimes], w,
                yerr=[r["standard"]["s2_rmse_std"] for r in regimes], capsize=3,
                label="Model A: Standard NN (MSE only)", color="#2E86C1", alpha=0.92, edgecolor="#1B4F72")
    b2 = ax.bar(x, [r["soft"]["s2_rmse_mean"] for r in regimes], w,
                yerr=[r["soft"]["s2_rmse_std"] for r in regimes], capsize=3,
                label="Model B: Soft Penalty (λ = 25)", color="#D68910", alpha=0.92, edgecolor="#7E5109")
    b3 = ax.bar(x + w, [r["hard"]["s2_rmse_mean"] for r in regimes], w,
                yerr=[r["hard"]["s2_rmse_std"] for r in regimes], capsize=3,
                label="Model C: Hard Constraint (softplus)", color="#1E8449", alpha=0.92, edgecolor="#145A32")

    ax.set_ylabel("Outlet Entropy s₂ RMSE [kJ/(kg·K)]", fontweight="bold")
    ax.set_title("Entropy Prediction Accuracy Across Four Regimes (Lower Is Better, 5 Seeds)", fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ymax = max(r["standard"]["s2_rmse_mean"] + r["standard"]["s2_rmse_std"] for r in regimes) * 1.25
    ax.set_ylim(0, ymax)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D5D8DC", loc="upper left", fontsize=9)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_entropy_rmse.png"), dpi=200)
    plt.close(fig)

    print("\nSaved updated 3-model figures and results_summary.json.")


if __name__ == "__main__":
    main()