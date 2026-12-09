import numpy as np


def compute_cost(X, y, theta):
    # J(theta) = 0.5 * sum((h_theta(x) - y)^2)
    residuals = X @ theta - y
    return 0.5 * float(np.dot(residuals, residuals))


def solve_normal_equation(X, y):
    # Solve (X^T X) theta = X^T y via np.linalg.solve
    xtx = X.T @ X
    xty = X.T @ y
    theta = np.linalg.solve(xtx, xty)
    j_star = compute_cost(X, y, theta)
    return theta, j_star


def check_stopping(cost, j_star, step, max_steps, eps=0.01, div_thresh=1e12):
    # Evaluate three stopping conditions in priority order
    if not np.isfinite(cost) or cost > div_thresh:
        return True, "condition_iii_diverged"
    if (cost - j_star) < eps:
        return True, "condition_i_converged"
    if step >= max_steps:
        return True, "condition_ii_max_steps"
    return False, None


def batch_gradient_descent(X, y, alpha, j_star, max_iters=10000, eps=0.01):
    # Full-batch gradient descent starting from theta = 0
    theta = np.zeros(X.shape[1], dtype=np.float64)
    cost_history = [compute_cost(X, y, theta)]

    for iteration in range(1, max_iters + 1):
        grad = X.T @ (X @ theta - y)
        theta = theta - alpha * grad
        cost = compute_cost(X, y, theta)
        cost_history.append(cost)

        stop, reason = check_stopping(cost, j_star, iteration, max_iters, eps)
        if stop:
            return theta, iteration, reason, np.array(cost_history)

    return theta, max_iters, "condition_ii_max_steps", np.array(cost_history)


def incremental_gradient_descent(X, y, alpha, j_star, seed, max_epochs=10000, eps=0.01):
    # Stochastic/incremental GD visiting examples in random order per epoch
    rng = np.random.default_rng(seed)
    m, d = X.shape
    theta = np.zeros(d, dtype=np.float64)
    cost_history = [compute_cost(X, y, theta)]

    for epoch in range(1, max_epochs + 1):
        indices = rng.permutation(m)
        for idx in indices:
            err = float(np.dot(X[idx], theta) - y[idx])
            theta = theta - alpha * err * X[idx]

        cost = compute_cost(X, y, theta)
        cost_history.append(cost)

        stop, reason = check_stopping(cost, j_star, epoch, max_epochs, eps)
        if stop:
            return theta, epoch, reason, np.array(cost_history)

    return theta, max_epochs, "condition_ii_max_steps", np.array(cost_history)

