import numpy as np
from typing import Tuple, Dict, List

# ----------------------------
# Hopfield with pseudoinverse
# ----------------------------

def sign_binary(x: np.ndarray) -> np.ndarray:
    """Binary sign activation returning +1/-1 (treat 0 as +1)."""
    y = np.where(x >= 0, 1, -1)
    return y.astype(int)

def energy(x: np.ndarray, W: np.ndarray) -> float:
    """Hopfield energy E(x) = -1/2 x^T W x (no biases, zero diagonal)."""
    return float(-0.5 * x.T @ W @ x)

def train_pseudoinverse(patterns: np.ndarray) -> np.ndarray:
    """
    Train Hopfield weights using pseudoinverse.
    patterns: shape (n_units, n_patterns) with entries in {+1, -1}
    Returns W with zero diagonal.
    """
    U = patterns  # (n, q)
    # W = U @ U^+  (U^+ is Moore-Penrose pseudoinverse)
    U_pinv = np.linalg.pinv(U)       # robust to non full rank
    W = U @ U_pinv                   # (n, n)
    # Remove self-connections (equivalent to subtracting I and zeroing diagonal)
    np.fill_diagonal(W, 0.0)
    # Symmetrize for safety (numerical)
    W = 0.5 * (W + W.T)
    return W

def hopfield_recall(
    W: np.ndarray,
    x0: np.ndarray,
    max_iters: int = 200,
    shuffle_each_iter: bool = True
) -> Tuple[np.ndarray, List[float]]:
    """
    Asynchronous update until convergence or max_iters.
    Returns final state and energy trace.
    """
    n = W.shape[0]
    x = x0.copy()
    energies = [energy(x, W)]
    rng = np.random.default_rng(42)
    for _ in range(max_iters):
        indices = np.arange(n)
        if shuffle_each_iter:
            rng.shuffle(indices)
        changed = False
        for i in indices:
            h = W[i, :] @ x
            new_state = 1 if h >= 0 else -1
            if new_state != x[i]:
                x[i] = new_state
                changed = True
        energies.append(energy(x, W))
        if not changed:
            break
    return x, energies

# ----------------------------
# Pattern generation (10x10)
# ----------------------------

# def circle_mask_10x10(cx: float, cy: float, radius: float) -> np.ndarray:
#     """
#     Return a 10x10 boolean mask for a filled circle with center (cx, cy) in pixel coords
#     and given radius (in pixels). Pixels are centered at integer grid points [0..9].
#     """
#     yy, xx = np.mgrid[0:10, 0:10]
#     dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
#     return dist2 <= radius ** 2

def circle_mask_10x10(cx: float, cy: float, radius: float) -> np.ndarray:
    """
    Return a 10x10 boolean mask for a hollow circle (1-pixel thick circumference) with center (cx, cy)
    and given radius (in pixels). Only circumference pixels are True.
    """
    yy, xx = np.mgrid[0:10, 0:10]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    int_dist = np.rint(np.sqrt(dist2)).astype(int)
    int_radius = int(round(radius))
    return int_dist == int_radius

def to_pm1(mask: np.ndarray) -> np.ndarray:
    """Map True->+1, False->-1 and flatten to shape (100,)."""
    return np.where(mask.ravel().astype(int) == 1, 1, -1)

def add_defects_and_noise(
    x: np.ndarray,
    figure_mask: np.ndarray,
    defect_ratio: float = 0.1,
    noise_ratio: float = 0.1,
    rng: np.random.Generator = np.random.default_rng(0)
) -> np.ndarray:
    """
    Flip a fraction of pixels INSIDE the figure (defects) and OUTSIDE the figure (noise).
    x: flattened {+1,-1} state of shape (100,)
    figure_mask: 10x10 boolean mask for the figure (True=figure pixel)
    """
    x_noisy = x.copy()
    # indices
    fig_idx = np.where(figure_mask.ravel())[0]
    bg_idx = np.where(~figure_mask.ravel())[0]
    # how many flips
    n_def = int(len(fig_idx) * defect_ratio)
    n_noise = int(len(bg_idx) * noise_ratio)
    # choose and flip
    if n_def > 0:
        flip_d = rng.choice(fig_idx, size=n_def, replace=False)
        x_noisy[flip_d] *= -1
    if n_noise > 0:
        flip_n = rng.choice(bg_idx, size=n_noise, replace=False)
        x_noisy[flip_n] *= -1
    return x_noisy

# ----------------------------
# Build training set (circles)
# ----------------------------

def build_circles_dataset() -> Tuple[np.ndarray, Dict[int, Dict]]:
    """
    Create 1 centered circle and several shifted circles on a 10x10 grid.
    Returns:
      patterns: shape (100, q) array in {+1,-1}
      meta: dict mapping column index -> {'dx': int, 'dy': int, 'mask': 10x10}
    """
    meta: Dict[int, Dict] = {}
    patterns: List[np.ndarray] = []
    idx = 0

    # Define centers (pixels). Use a small radius so shifts are distinguishable.
    base_radius = 3.0
    centers = [
        (5.0, 5.0, 0, 0),   # centered
        (6.0, 5.0, +1, 0),
        (4.0, 5.0, -1, 0),
        (5.0, 6.0, 0, +1),
        (5.0, 4.0, 0, -1),
        (6.0, 6.0, +1, +1),
        (4.0, 6.0, -1, +1),
        (6.0, 4.0, +1, -1),
        (4.0, 4.0, -1, -1)
    ]

    for cx, cy, dx, dy in centers:
        mask = circle_mask_10x10(cx, cy, base_radius)
        vec = to_pm1(mask)
        patterns.append(vec)
        meta[idx] = {"dx": dx, "dy": -dy, "mask": mask, "cx": cx, "cy": cy}
        idx += 1

    P = np.stack(patterns, axis=1)  # (100, q)
    return P, meta

def classify_by_correlation(x: np.ndarray, patterns: np.ndarray) -> int:
    """
    Return index of stored pattern with maximum normalized correlation with x.
    """
    # Correlation proportional to dot product since states are ±1
    dots = patterns.T @ x  # (q,)
    return int(np.argmax(dots))



# ----------------------------
# Helper: print all patterns as 10x10 grids
# ----------------------------
def print_patterns(
    P: np.ndarray,
    meta: Dict[int, Dict],
    on_char: str = "█",
    off_char: str = " ",
    show_header: bool = True
):
    """
    Print all patterns (10x10) to the terminal with given characters for +1/-1.

    Parameters:
        P: np.ndarray
            Array of patterns, shape (100, q), entries in {+1, -1}.
        meta: Dict[int, Dict]
            Metadata for each pattern index, must include 'dx' and 'dy' for display.
        on_char: str
            Character to print for +1 pixels (default: "█").
        off_char: str
            Character to print for -1 pixels (default: " ").
        show_header: bool
            Whether to print the pattern header line (default: True).

    Prints each pattern as a 10x10 grid, one after another.
    """
    for idx in range(P.shape[1]):
        if show_header:
            print(f"Pattern {idx}: cx={meta[idx]['cx']}, cy={meta[idx]['cy']}, dx={meta[idx]['dx']}, dy={meta[idx]['dy']}")
        print('#' * 12)
        g = P[:, idx].reshape(10, 10)
        for row in g:
            line = "".join(on_char if v > 0 else off_char for v in row)
            print(f"#{line}#")
        print('#' * 12)


# ----------------------------
# Helper: print vector with guessed displacement
# ----------------------------
def print_with_displacement_guess(
    v: np.ndarray,
    P: np.ndarray,
    meta: Dict[int, Dict],
    label: str,
    show_guess: bool = True
) -> None:
    """
    Classify vector v against stored patterns P to guess displacement,
    then print v with the same rendering style and a header showing the guessed (dx, dy).
    If show_guess is False, do not print guessed displacement; just print the pattern.
    """
    if show_guess:
        idx = classify_by_correlation(v, P)
        dx, dy = meta[idx]["dx"], meta[idx]["dy"]
        cx, cy = meta[idx]["cx"], meta[idx]["cy"]

        print(f"{label}  (nearest pattern: idx={idx}, dx={dx}, dy={dy}), center=({cx}, {cy}) ")
        print_patterns(v.reshape(-1, 1), {0: {"dx": dx, "dy": dy}}, show_header=False)
    else:
        # Print without classification info, use no header
        print(f"{label}")
        print_patterns(v.reshape(-1, 1), {0: {"dx": 0, "dy": 0}}, show_header=False)

def run_recovery_suite(
    W: np.ndarray,
    P: np.ndarray,
    meta: Dict[int, Dict],
    indices: List[int],
    defect_ratio: float = 0.15,
    noise_ratio: float = 0.15,
    max_iters: int = 300,
    rng_seed: int = 7,
    reveal_corrupted: bool = False
) -> None:
    """
    For each target index in `indices`:
      - corrupt the stored pattern with given defect/noise ratios,
      - run Hopfield recall,
      - print a compact summary,
      - print the corrupted figure (optionally hiding the guess),
      - print the recovered figure with the detected displacement.

    Args:
        W: weight matrix (n x n)
        P: patterns matrix (n x q), entries in {+1, -1}
        meta: per-pattern metadata with keys 'dx', 'dy', 'mask', 'cx', 'cy'
        indices: list of target pattern indices to corrupt and recover
        defect_ratio: fraction of figure pixels to flip (defects)
        noise_ratio: fraction of background pixels to flip (noise)
        max_iters: max iterations for recall
        rng_seed: base seed for reproducibility
        reveal_corrupted: if True, also prints guessed (dx, dy) for corrupted input
    """
    for target_idx in indices:
        # Build corrupted input from the chosen ground-truth pattern
        x_true = P[:, target_idx]
        fig_mask = meta[target_idx]["mask"]
        rng_local = np.random.default_rng(rng_seed + int(target_idx))  # deterministic per target
        x_corrupted = add_defects_and_noise(
            x_true, fig_mask, defect_ratio=defect_ratio, noise_ratio=noise_ratio, rng=rng_local
        )

        # Recall
        x_rec, E_trace = hopfield_recall(W, x_corrupted, max_iters=max_iters, shuffle_each_iter=True)

        # Classification of the recovered state
        best_idx = classify_by_correlation(x_rec, P)
        dx, dy = meta[best_idx]["dx"], meta[best_idx]["dy"]
        cx, cy = meta[best_idx]["cx"], meta[best_idx]["cy"]

        # Ground-truth info (for context)
        g_dx, g_dy = meta[target_idx]["dx"], meta[target_idx]["dy"]
        g_cx, g_cy = meta[target_idx]["cx"], meta[target_idx]["cy"]

        # Summary
        print("\n============================================================")
        print(f"Experiment target index: {target_idx}  (ground-truth dx={g_dx}, dy={g_dy}, center=({g_cx}, {g_cy}))")
        print(f"Recovered in {len(E_trace)-1} iterations")
        print(f"Recovered as pattern index: {best_idx}  (dx={dx}, dy={dy}, center=({cx}, {cy}))")

        # Visuals (consistent style)
        print_with_displacement_guess(x_corrupted, P, meta, "-- Corrupted input --", show_guess=reveal_corrupted)
        print_with_displacement_guess(x_rec, P, meta, "-- Recovered output --", show_guess=True)        

# ----------------------------
# Demo pipeline
# ----------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(7)

    # 1) Build patterns (training set)
    P, meta = build_circles_dataset()  # P shape: (100, q)

    print_patterns(P, meta)

    # 2) Train Hopfield via pseudoinverse
    W = train_pseudoinverse(P)

    print("=== Hopfield (pseudoinverse) on 10x10 circles ===")
    print(f"Stored patterns: {P.shape[1]}  |  Units: {P.shape[0]}")

    # 3) Run experiments on multiple indices (example: [0, 5, 8])
    run_recovery_suite(
        W, P, meta,
        indices=[0, 5, 8],
        defect_ratio=0.15,
        noise_ratio=0.15,
        max_iters=300,
        rng_seed=7,
        reveal_corrupted=False
    )