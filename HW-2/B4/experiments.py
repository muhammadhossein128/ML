import numpy as np
import matplotlib.pyplot as plt
from preprocessing import (
    load_house_data,
    build_design_matrix,
    standardize_features,
    unscale_theta
)
from linear_regression import (
    solve_normal_equation,
    batch_gradient_descent,
    incremental_gradient_descent
)


def compute_summary_stats(values):
    # Compute mean, std, min, max, median, and IQR
    arr = np.array(values, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25, 75])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25)
    }


def plot_batch_convergence(histories, save_path="batch_gd_convergence.png"):
    # Plot J(theta) vs iteration on a logarithmic y-axis
    plt.figure(figsize=(8, 5))
    colors = ["#FF6B00", "#1F77B4", "#2CA02C"]
    for idx, (alpha, hist) in enumerate(histories.items()):
        iters = np.arange(len(hist))
        plt.plot(
            iters,
            hist,
            label=f"Batch GD (alpha={alpha}, 1 run)",
            color=colors[idx % len(colors)],
            linewidth=2
        )
    plt.yscale("log")
    plt.xlabel("Iteration Number")
    plt.ylabel("Cost J(theta) [log scale]")
    plt.title("Batch Gradient Descent Convergence on Standardized Features (1 Run per Alpha)")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_incremental_comparison(inc_histories, save_path="incremental_gd_sample_runs.png"):
    # Plot representative seed=0 runs for incremental GD on log scale
    plt.figure(figsize=(8, 5))
    colors = ["#FF6B00", "#1F77B4"]
    for idx, (alpha, hist) in enumerate(inc_histories.items()):
        epochs = np.arange(len(hist))
        plt.plot(
            epochs,
            hist,
            label=f"Incremental GD (alpha={alpha}, seed=0 of 20 runs)",
            color=colors[idx % len(colors)],
            linewidth=1.8
        )
    plt.yscale("log")
    plt.xlabel("Epoch Number")
    plt.ylabel("Cost J(theta) [log scale]")
    plt.title("Incremental Gradient Descent Trajectory (Seed 0 Shown out of 20 Runs)")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def run_b4_experiments():
    raw_features, y = load_house_data()
    X_raw = build_design_matrix(raw_features)
    scaled_features, mean, std = standardize_features(raw_features)
    X_scaled = build_design_matrix(scaled_features)

    # 1. Normal equation on raw and scaled features
    theta_ne_raw, j_star = solve_normal_equation(X_raw, y)
    theta_ne_scaled, j_star_scaled = solve_normal_equation(X_scaled, y)
    theta_ne_unscaled = unscale_theta(theta_ne_scaled, mean, std)

    print("=== 1. Normal Equation Solution ===")
    print(f"theta (raw units):      {np.round(theta_ne_raw, 6)}")
    print(f"theta (unscaled check): {np.round(theta_ne_unscaled, 6)}")
    print(f"Optimal cost J*:        {j_star:.6f}\n")

    # 3. Raw features batch GD
    theta_raw_gd, iters_raw, reason_raw, hist_raw = batch_gradient_descent(
        X_raw, y, alpha=1e-6, j_star=j_star
    )
    print("=== 3. Batch GD on Raw Features (alpha=1e-6) ===")
    print(f"Stopping reason: {reason_raw} at iteration {iters_raw}")
    print(f"Initial J(0):    {hist_raw[0]:.6f}")
    print(f"After iter 1 J:  {hist_raw[1]:.6e}")
    print(f"Final J:         {hist_raw[-1]:.6e}\n")

    # 4. Scaled features batch GD
    print("=== 4. Batch GD on Standardized Features ===")
    batch_alphas = [0.01, 0.05, 0.1]
    batch_histories = {}
    batch_thetas_orig = {}

    for alpha in batch_alphas:
        th_sc, iters, reason, hist = batch_gradient_descent(
            X_scaled, y, alpha=alpha, j_star=j_star
        )
        batch_histories[alpha] = hist
        batch_thetas_orig[alpha] = unscale_theta(th_sc, mean, std)
        print(f"alpha={alpha:<4} -> iterations: {iters:<5} | reason: {reason} | final J: {hist[-1]:.6f}")
    print()

    plot_batch_convergence(batch_histories)

    # 5. Incremental GD experiment across 20 seeds
    print("=== 5. Incremental GD Experiment (20 seeds: 0..19) ===")
    inc_alphas = [0.01, 0.05]
    seeds = list(range(20))
    inc_sample_histories = {}
    inc_rep_thetas_orig = {}

    for alpha in inc_alphas:
        converged_epochs = []
        cond_ii_runs = []
        cond_iii_runs = []

        for seed in seeds:
            th_sc, epochs, reason, hist = incremental_gradient_descent(
                X_scaled, y, alpha=alpha, j_star=j_star, seed=seed
            )
            if seed == 0:
                inc_sample_histories[alpha] = hist
                inc_rep_thetas_orig[alpha] = unscale_theta(th_sc, mean, std)

            if reason == "condition_i_converged":
                converged_epochs.append(epochs)
            elif reason == "condition_ii_max_steps":
                cond_ii_runs.append((seed, epochs, hist[-1]))
            else:
                cond_iii_runs.append((seed, epochs, hist[-1]))

        print(f"Alpha = {alpha}:")
        print(f"  Condition (i) converged runs:  {len(converged_epochs)}/20")
        print(f"  Condition (ii) max-epoch runs: {len(cond_ii_runs)}/20")
        print(f"  Condition (iii) diverged runs: {len(cond_iii_runs)}/20")

        if converged_epochs:
            stats = compute_summary_stats(converged_epochs)
            print(
                f"  Epochs (Cond i): mean={stats['mean']:.2f}, std={stats['std']:.2f}, "
                f"min={stats['min']:.0f}, max={stats['max']:.0f}, "
                f"median={stats['median']:.2f}, IQR={stats['iqr']:.2f}"
            )
    print()

    plot_incremental_comparison(inc_sample_histories)

    # 6. Parameter comparison in original units
    print("=== 6. Theta Comparison in Original Units ===")
    print(f"{'Method':<28} | {'theta_0':>12} | {'theta_1':>12} | {'theta_2':>12}")
    print("-" * 73)
    print(f"{'Normal Equation':<28} | {theta_ne_raw[0]:12.6f} | {theta_ne_raw[1]:12.6f} | {theta_ne_raw[2]:12.6f}")
    th_b05 = batch_thetas_orig[0.05]
    print(f"{'Batch GD (alpha=0.05)':<28} | {th_b05[0]:12.6f} | {th_b05[1]:12.6f} | {th_b05[2]:12.6f}")
    th_i05 = inc_rep_thetas_orig[0.05]
    print(f"{'Incremental GD (a=0.05, s=0)':<28} | {th_i05[0]:12.6f} | {th_i05[1]:12.6f} | {th_i05[2]:12.6f}")
    print()

    # 7. Predict price for 2000 ft^2 and 3 bedrooms
    x_query = np.array([1.0, 2000.0, 3.0], dtype=np.float64)
    pred_ne = float(np.dot(x_query, theta_ne_raw))
    pred_batch = float(np.dot(x_query, th_b05))
    pred_inc = float(np.dot(x_query, th_i05))

    print("=== 7. Prediction for (2000 ft^2, 3 bedrooms) ===")
    print(f"Normal Equation prediction: ${pred_ne:.3f}k (${pred_ne * 1000:,.2f})")
    print(f"Batch GD prediction:        ${pred_batch:.3f}k (${pred_batch * 1000:,.2f})")
    print(f"Incremental GD prediction:  ${pred_inc:.3f}k (${pred_inc * 1000:,.2f})")
