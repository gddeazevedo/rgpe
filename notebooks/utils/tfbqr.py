"""Training-free Pauli regression for caller-supplied Ket circuits."""

from itertools import product

import numpy as np
from ket import Process, dump


def full_pauli_labels(n_qubits):
    """List the Pauli basis. The rightmost symbol acts on qubit 0."""
    if not isinstance(n_qubits, (int, np.integer)) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer.")
    return ["".join(symbols) for symbols in product("IXYZ", repeat=n_qubits)]


def _state_vector(x, circuit, n_qubits, circuit_kwargs):
    process = Process(simulator="dense", num_qubits=n_qubits)
    qubits = process.alloc(n_qubits)
    circuit(x, qubits, **circuit_kwargs)
    state = np.zeros(2 ** n_qubits, dtype=complex)
    for index, amplitude in dump(qubits).get().items():
        state[index] = amplitude
    norm = np.linalg.norm(state)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("The circuit did not produce a finite, nonzero state.")
    return state / norm


def _pauli_action(label, basis):
    """Return the destination indices and phases of a Pauli operator."""
    flip = 0
    phase = np.ones(len(basis), dtype=complex)
    for bit, symbol in enumerate(label):
        mask = 1 << bit
        if symbol in "XY":
            flip |= mask
        if symbol in "YZ":
            phase *= 1 - 2 * ((basis & mask) != 0)
        if symbol == "Y":
            phase *= 1j
    return basis ^ flip, phase


def _pauli_matrix(X, circuit, n_qubits, labels, preprocessor, circuit_kwargs):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not all(X.shape):
        raise ValueError("X must be a nonempty two-dimensional feature matrix.")
    if preprocessor is not None:
        transformed = np.asarray(preprocessor(X), dtype=float)
        if transformed.ndim != 2 or transformed.shape[0] != len(X):
            raise ValueError("preprocessor must return a matrix with one row per sample.")
        X = transformed
    if not X.shape[1] or not np.isfinite(X).all():
        raise ValueError("Circuit inputs must have at least one column and be finite.")
    if n_qubits is None:
        n_qubits = X.shape[1]
    if not isinstance(n_qubits, (int, np.integer)) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer.")
    labels = tuple(full_pauli_labels(n_qubits) if labels is None else labels)
    if not labels or any(len(p) != n_qubits or set(p) - set("IXYZ") for p in labels):
        raise ValueError("Provide Pauli labels with one I/X/Y/Z per qubit.")
    circuit_kwargs = {} if circuit_kwargs is None else circuit_kwargs
    states = np.stack([_state_vector(x, circuit, n_qubits, circuit_kwargs) for x in X])
    conjugates = states.conj()
    basis = np.arange(states.shape[1])
    A = np.empty((len(X), len(labels)))
    for column, label in enumerate(labels):
        destination, phase = _pauli_action(label, basis)
        A[:, column] = np.sum(conjugates[:, destination] * phase * states, axis=1).real
    return A, labels


def build_pauli_matrix_full(
    X, circuit, *, n_qubits=None, labels=None, preprocessor=None, circuit_kwargs=None,
):
    """Compute Pauli expectations, with one row per sample and column per label.

    The caller's circuit must apply Ket gates in place via
    `circuit(x, qubits, **circuit_kwargs)`. Pass data maps and circuit settings
    through circuit_kwargs. The optional preprocessor receives the whole matrix.
    By default the preprocessed column count sets n_qubits and all Pauli labels
    are evaluated. Pass labels to restrict the scan (the full basis has 4**n terms).
    """
    A, _ = _pauli_matrix(X, circuit, n_qubits, labels, preprocessor, circuit_kwargs)
    return A


def calculate_axis_mses(A, y):
    """Return the minimum and per-axis affine-regression MSE, and target variance."""
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if A.ndim != 2 or not all(A.shape) or len(y) != len(A):
        raise ValueError("A must be nonempty with one row per target.")
    if not np.isfinite(A).all() or not np.isfinite(y).all():
        raise ValueError("A and y must contain finite values.")
    centered_y = y - y.mean()
    var_y = float(np.mean(centered_y ** 2))
    if var_y == 0:
        return 0.0, np.zeros(A.shape[1]), var_y

    centered_A = A - A.mean(axis=0)
    var_A = np.mean(centered_A ** 2, axis=0)
    cov = centered_A.T @ centered_y / len(y)
    r2 = np.divide(
        cov ** 2, var_A * var_y, out=np.zeros_like(var_A), where=var_A > 1e-12
    )
    mses = var_y * (1.0 - np.clip(r2, 0.0, 1.0))
    return float(mses.min()), mses, var_y


def adaptive_mc_certified(
    all_mses, tau, *, delta_total=0.05, t0=50, batch=20, t_max=None,
    eps_min=0.15, t_futility_cap=128, seed=42,
):
    """Sample axis errors without replacement using the notebook's stopping rule.

    Its Hoeffding lower bound is pointwise. The 'certified' stop reason does
    not establish simultaneous coverage across adaptive checks.
    """
    all_mses = np.asarray(all_mses, dtype=float)
    if all_mses.ndim != 1 or not all_mses.size or not np.isfinite(all_mses).all():
        raise ValueError("all_mses must be a nonempty, finite vector.")
    if not 0 < delta_total < 1 or not np.isfinite(tau):
        raise ValueError("delta_total must be in (0, 1) and tau must be finite.")

    size = len(all_mses)
    budget = size if t_max is None else min(size, max(1, int(t_max)))
    t = min(budget, max(1, int(t0)))
    batch = max(1, int(batch))
    futility_cap = min(budget, max(t, int(t_futility_cap)))
    rng = np.random.default_rng(seed)
    pilot = rng.choice(size, size=t, replace=False)
    remaining = np.setdiff1d(np.arange(size), pilot)
    rng.shuffle(remaining)
    order = np.concatenate((pilot, remaining))
    successes = int(np.sum(all_mses[pilot] <= tau))
    log_confidence = np.log(2.0 / delta_total)

    while True:
        p_hat = successes / t
        eps = np.sqrt(log_confidence / (2.0 * t))
        p_lower = max(0.0, p_hat - eps)
        t_req = log_confidence / -np.log1p(-p_lower) if p_lower > 0 else np.inf
        if t >= t_req:
            stop_reason = "certified"
            break
        if not successes and eps < eps_min:
            stop_reason = "futility_eps"
            break
        if not successes and t >= futility_cap:
            stop_reason = "futility_cap"
            break
        if t >= budget:
            stop_reason = "budget"
            break
        end = min(t + batch, budget)
        successes += int(np.sum(all_mses[order[t:end]] <= tau))
        t = end

    examined = order[:t]
    best_index = int(examined[np.argmin(all_mses[examined])])
    return {
        "t_used": t,
        "t_req_pred": int(np.ceil(t_req)) if np.isfinite(t_req) else size,
        "p_L_final": float(p_lower),
        "p_hat_final": float(p_hat),
        "s_successes": successes,
        "best_index": best_index,
        "mse_hat_adaptive": float(all_mses[best_index]),
        "stop_reason": stop_reason,
    }


def evaluate_config(
    X, y, circuit, *, n_qubits=None, labels=None, preprocessor=None,
    circuit_kwargs=None, tau=None, mc_options=None,
):
    """Rank the supplied Pauli axes by MSE and optionally run the adaptive scan."""
    A, labels = _pauli_matrix(X, circuit, n_qubits, labels, preprocessor, circuit_kwargs)
    mse, axis_mses, var_y = calculate_axis_mses(A, y)
    result = {
        "best_pauli": labels[np.argmin(axis_mses)],
        "mse_axis_true": mse,
        "axis_mses": dict(zip(labels, axis_mses)),
        "var_y": var_y,
    }
    if tau is not None:
        options = {} if mc_options is None else mc_options
        scan = adaptive_mc_certified(axis_mses, tau, **options)
        result["adaptive"] = {**scan, "best_pauli": labels[scan["best_index"]]}
    return result
