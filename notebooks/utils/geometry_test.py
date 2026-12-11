import numpy as np
from scipy.linalg import eigh, solve


def _normalize_trace(K):
    K = np.asarray(K)
    return K * (len(K) / np.trace(K).real)


def geometric_difference(K1, K2, l=0.0):
    K1, K2 = _normalize_trace(K1), _normalize_trace(K2)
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


def geometry_result(g, s_classical, s_quantum, n, *, small_ratio=0.1, rel_tol=0.25):
    if not (0 < rel_tol < 1 and 0 < small_ratio <= 1 - rel_tol):
        raise ValueError("As faixas de muito menor e aproximado devem ser válidas e não se sobrepor.")

    g_rel = g / np.sqrt(n)
    s_classical_rel = s_classical / n
    s_quantum_rel = s_quantum / n
    g_regime = _regime(g_rel, small_ratio, rel_tol)
    classical_regime = _regime(s_classical_rel, small_ratio, rel_tol)
    quantum_regime = _regime(s_quantum_rel, small_ratio, rel_tol)

    decision = "inconclusivo"
    if g_regime == "muito_menor":
        decision = "classico_competitivo"
    elif g_regime == "aproximado":
        if classical_regime == "muito_menor":
            decision = "classico"
        elif classical_regime == "aproximado":
            if quantum_regime == "muito_menor":
                decision = "potencial_quantico"
            elif quantum_regime == "aproximado":
                decision = "alvo_dificil"

    return {
        "g": g,
        "g_over_sqrt_n": g_rel,
        "g_regime": g_regime,
        "classical_error_bound": s_classical_rel,
        "classical_regime": classical_regime,
        "quantum_error_bound": s_quantum_rel,
        "quantum_regime": quantum_regime,
        "decision": decision,
    }


def geometry_test(K_classical, K_quantum, y, l=1e-3, *, small_ratio=0.1, rel_tol=0.25):
    n = len(K_classical)
    if len(K_quantum) != n:
        raise ValueError("Os kernels clássico e quântico devem ter o mesmo número de amostras.")

    return geometry_result(
        geometric_difference(K_quantum, K_classical, l),
        S(K_classical, y, l),
        S(K_quantum, y, l),
        n,
        small_ratio=small_ratio,
        rel_tol=rel_tol,
    )
