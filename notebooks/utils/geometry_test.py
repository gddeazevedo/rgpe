import numpy as np
from scipy.linalg import eigh, solve


def _normalize_trace(K):
    K = np.asarray(K)
    return K * (len(K) / np.trace(K).real)


def geometric_difference(K1, K2, l=0.0):
    K1 = _normalize_trace(K1)
    K2 = _normalize_trace(K2)
    lambda_K1, V = eigh(K1)
    sqrt_lambda_K1 = np.sqrt(lambda_K1.clip(min=0))
    sqrt_K1 = (V * sqrt_lambda_K1) @ V.conj().T
    B = solve(K2 + l * np.eye(len(K2)), sqrt_K1, assume_a="pos")
    A = B.conj().T @ (K2 @ B)
    return float(np.sqrt(np.linalg.norm(A, ord=np.inf)))


def S(K, y, l):
    K = _normalize_trace(K)
    n = len(K)
    y = np.asarray(y).reshape(n)
    K_inv = np.linalg.inv(K + l * np.eye(n))
    return float((y.conj() @ K_inv @ K @ K_inv @ y).real)


def _regime(ratio, small_ratio, rel_tol):
    if 0 <= ratio < small_ratio:
        return "muito_menor"
    if abs(ratio - 1) <= rel_tol:
        return "aproximado"
    return "inconclusivo"


def geometry_result(g, s1, s2, n, *, small_ratio=0.1, rel_tol=0.25):
    if not (0 < rel_tol < 1 and 0 < small_ratio <= 1 - rel_tol):
        raise ValueError("As faixas de muito menor e aproximado devem ser válidas e não se sobrepor.")

    g_rel = g / np.sqrt(n)
    s1_rel = s1 / n
    s2_rel = s2 / n
    g_regime = _regime(g_rel, small_ratio, rel_tol)
    k1_regime = _regime(s1_rel, small_ratio, rel_tol)
    k2_regime = _regime(s2_rel, small_ratio, rel_tol)

    decision = "inconclusivo"
    if g_regime == "muito_menor":
        decision = "k2_competitivo"
    elif g_regime == "aproximado":
        if k2_regime == "muito_menor":
            decision = "k2"
        elif k2_regime == "aproximado":
            if k1_regime == "muito_menor":
                decision = "potencial_k1"
            elif k1_regime == "aproximado":
                decision = "alvo_dificil"

    return {
        "g": g,
        "g_over_sqrt_n": g_rel,
        "g_regime": g_regime,
        "s1_over_n": s1_rel,
        "k1_regime": k1_regime,
        "s2_over_n": s2_rel,
        "k2_regime": k2_regime,
        "decision": decision,
    }


def geometry_test(K1, K2, y, l=1e-3, *, small_ratio=0.1, rel_tol=0.25):
    n = len(K1)
    if len(K2) != n:
        raise ValueError("K1 e K2 devem ter o mesmo número de amostras.")

    return geometry_result(
        geometric_difference(K1, K2, l),
        S(K1, y, l),
        S(K2, y, l),
        n,
        small_ratio=small_ratio,
        rel_tol=rel_tol,
    )
