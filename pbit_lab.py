#!/usr/bin/env python3
"""
=============================================================
PBIT LAB — rete di p-bit con autoreferenzialita' regolabile
=============================================================

Cosa fa:
    Costruisce una rete di p-bit (bit probabilistici) accoppiati
    e la lascia rilassare verso il minimo di energia di un
    problema di Ising.

    Il problema e' generato a caso, ma il minimo vero viene
    calcolato per forza bruta (n <= 20). Quindi si sa sempre
    se la rete ha trovato la risposta giusta o no.

Il parametro ALPHA:
    E' il peso che ogni unita' da' al proprio stato precedente
    rispetto a quello che le dicono le altre.

        alpha = 0     -> ascolta solo le altre
        alpha = 0.25  -> un quarto se stessa, tre quarti le altre
        alpha = 1     -> ascolta solo se stessa (si blocca)

Uso:
    python pbit_lab.py              # sweep di alpha su n=8
    python pbit_lab.py --n 12       # altra taglia
    python pbit_lab.py --scan-n     # verifica se l'optimum e' 1/n

Dipendenze: solo numpy.
"""

import argparse
import itertools
import numpy as np


# ------------------------------------------------------------
# PROBLEMA
# ------------------------------------------------------------

def make_problem(n, rng):
    """Ising a caso: accoppiamenti simmetrici, campo nullo."""
    J = rng.normal(0.0, 1.0, size=(n, n))
    J = (J + J.T) / 2.0
    np.fill_diagonal(J, 0.0)
    h = np.zeros(n)
    return J, h


def energy(m, J, h):
    return -0.5 * m @ J @ m - h @ m


def ground_truth(J, h):
    """Minimo esatto per forza bruta. Solo per n piccolo."""
    n = len(h)
    best_e = np.inf
    best_m = None
    for bits in itertools.product((-1, 1), repeat=n):
        m = np.array(bits, dtype=np.float64)
        e = energy(m, J, h)
        if e < best_e:
            best_e, best_m = e, m
    return best_e, best_m


# ------------------------------------------------------------
# RETE DI P-BIT
# ------------------------------------------------------------

def pbit_run(J, h, alpha, steps, beta0, beta1, rng):
    """
    Un p-bit non vale 0 o 1: vale 1 con una certa probabilita'.
    L'aggiornamento e' quello standard:

        m_i = sign( tanh(beta * I_i) - r ),  r uniforme in (-1,1)

    dove I_i e' l'ingresso dell'unita' i. Qui l'ingresso mescola
    il proprio stato (peso alpha) con quello degli accoppiati
    (peso 1-alpha).

    beta cresce da beta0 a beta1: all'inizio la rete esplora
    (molto rumore), alla fine si assesta (poco rumore).
    """
    n = len(h)
    m = rng.choice([-1.0, 1.0], size=n)

    best_e = energy(m, J, h)
    best_m = m.copy()

    betas = np.geomspace(beta0, beta1, steps)

    for beta in betas:
        # aggiornamento asincrono, ordine casuale
        for i in rng.permutation(n):
            coupling = J[i] @ m + h[i]
            inp = alpha * m[i] + (1.0 - alpha) * coupling
            p = np.tanh(beta * inp)
            m[i] = 1.0 if p > rng.uniform(-1.0, 1.0) else -1.0

        e = energy(m, J, h)
        if e < best_e:
            best_e = e
            best_m = m.copy()

    return best_e, best_m


# ------------------------------------------------------------
# ESPERIMENTI
# ------------------------------------------------------------

def sweep_alpha(n, alphas, trials, steps, seed):
    """Per ogni alpha: quante volte su 'trials' trova il minimo vero."""
    rng = np.random.default_rng(seed)
    out = []

    # un problema nuovo per ogni tentativo, cosi' non si misura
    # la fortuna su un singolo caso
    problems = [make_problem(n, rng) for _ in range(trials)]
    truths = [ground_truth(J, h) for J, h in problems]

    for alpha in alphas:
        hits = 0
        gaps = []
        for (J, h), (e_true, _) in zip(problems, truths):
            e, _ = pbit_run(J, h, alpha, steps, 0.1, 5.0, rng)
            # scarto relativo dal minimo vero
            gaps.append(abs(e - e_true) / abs(e_true))
            if abs(e - e_true) < 1e-9:
                hits += 1
        out.append((alpha, hits / trials, float(np.mean(gaps))))

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="numero di p-bit")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scan-n", action="store_true",
                    help="ripete lo sweep per n=4,6,8,10")
    args = ap.parse_args()

    alphas = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 0.9]

    sizes = [4, 6, 8, 10] if args.scan_n else [args.n]

    for n in sizes:
        print()
        print("=" * 58)
        print(f"n = {n} p-bit   |   {args.trials} problemi   |   "
              f"{args.steps} passi")
        print("=" * 58)
        print(f"{'alpha':>6}  {'1/n?':>5}  {'successi':>9}  {'scarto medio':>13}")
        print("-" * 58)

        rows = sweep_alpha(n, alphas, args.trials, args.steps, args.seed)

        for alpha, hit, gap in rows:
            mark = "  <--" if abs(alpha - 1.0 / n) < 0.03 else ""
            print(f"{alpha:6.2f}  {'':>5}  {hit:8.0%}  {gap:12.4f}{mark}")

        best = max(rows, key=lambda r: r[1])
        print("-" * 58)
        print(f"migliore: alpha = {best[0]:.2f}   "
              f"(1/n = {1.0/n:.3f})   successi = {best[1]:.0%}")

    print()


if __name__ == "__main__":
    main()
