import numpy as np


def load_house_data():
    # House price dataset
    raw_features = np.array([
        [2104.0, 3.0],
        [1600.0, 3.0],
        [2400.0, 3.0],
        [1416.0, 2.0],
        [3000.0, 4.0]
    ], dtype=np.float64)
    y = np.array([400.0, 330.0, 369.0, 232.0, 540.0], dtype=np.float64)
    return raw_features, y


def build_design_matrix(features):
    # Prepend bias column of ones (x0 = 1)
    m = features.shape[0]
    ones = np.ones((m, 1), dtype=np.float64)
    return np.hstack((ones, features))


def standardize_features(features):
    # Subtract mean and divide by std for each feature
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0, ddof=0)
    scaled = (features - mean) / std
    return scaled, mean, std


def unscale_theta(theta_scaled, mean, std):
    # Convert scaled parameters back to original feature units
    theta_orig = np.zeros_like(theta_scaled, dtype=np.float64)
    theta_orig[1:] = theta_scaled[1:] / std
    theta_orig[0] = theta_scaled[0] - np.sum((theta_scaled[1:] * mean) / std)
    return theta_orig

