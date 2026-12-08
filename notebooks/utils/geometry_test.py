import numpy as np


def _normalize_trace(K):
    K = np.asarray(K)
    return K * (len(K) / np.trace(K).real)


def geometric_difference(K1, K2, l=0.0):
    K1 = _normalize_trace(K1)
    K2 = _normalize_trace(K2)
    n = len(K2)
    K2_inv = np.linalg.inv(K2 + l * np.eye(n))
    product = K1 @ K2_inv @ K2 @ K2_inv
    return float(np.sqrt(np.max(np.abs(np.linalg.eigvals(product)))))


def S(K, y, l):
    K = _normalize_trace(K)
    n = len(K)
    y = np.asarray(y).reshape(n)
    K_inv = np.linalg.inv(K + l * np.eye(n))
    return float((y.conj() @ K_inv @ K @ K_inv @ y).real)


def geometry_test(K_classical, K_quantum, y, l=1e-3):
    n = len(K_classical)
    if len(K_quantum) != n:
        raise ValueError("Os kernels clássico e quântico devem ter o mesmo número de amostras.")
    g = geometric_difference(K_quantum, K_classical, l)
    sqrt_n = np.sqrt(n)
    s_classical = S(K_classical, y, l)
    s_quantum = S(K_quantum, y, l)
    cutoff = 0.1

    if g < cutoff * sqrt_n:
        decision = "classico_competitivo"
    elif s_classical < cutoff * n:
        decision = "classico"
    elif s_quantum < cutoff * n:
        decision = "potencial_quantico"
    else:
        decision = "alvo_dificil"

    return {
        "g": g,
        "g_over_sqrt_n": float(g / sqrt_n),
        "s_classical_over_n": s_classical / n,
        "s_quantum_over_n": s_quantum / n,
        "decision": decision,
    }
