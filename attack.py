import numpy as np

def apply_attack(weights, attack_level):
    if attack_level == 1:  # Label-flip
        return [-w for w in weights]
    elif attack_level == 2:  # Random noise
        return [w + np.random.normal(0, 0.1 * np.std(weights)) for w in weights]
    elif attack_level == 3:  # Adaptive
        return [w * 0.7 + np.random.normal(0, 0.05 * np.std(weights)) for w in weights]
    else:
        return weights