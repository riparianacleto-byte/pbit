#!/usr/bin/env python3
"""
=============================================================
PBIT GRANDE — test pesanti per Android, versione vettorizzata
=============================================================

Due differenze rispetto a pbit_lab.py:

1) VETTORIZZATO.
   Aggiorna tutte le istanze e tutte le repliche in un colpo
   solo con numpy. Il ciclo Python resta solo sugli spin.
   Sulla stessa macchina va decine di volte piu' veloce.

2) NIENTE FORZA BRUTA.
   La forza bruta muore oltre n=22. Qui si usano due famiglie
   di problemi dove il minimo e' noto o stimabile:

   PIANTATO (minimo DIMOSTRABILE)
       Si sceglie una configurazione s a caso e si costruisce
       J[i][j] = s[i]*s[j]*w  con w>0 sempre.
       Allora nessuna configurazione puo' fare meglio di s:
       il minimo vero e' -0.5*somma(w), senza doverlo cercare.
       Funziona a qualunque n: 100, 500, 2000.

   FRUSTRATO (minimo NON noto)
       Si capovolge il segno di una frazione f di legami.
       Non c'e' piu' garanzia: si misura lo scarto dal miglior
       risultato trovato da una corsa lunga di riferimento.
       E' il test onesto, quello che puo' farti fallire.

Uso:
    python pbit_grande.py                 # giro standard
    python pbit_grande.py --n 500         # istanza grande
    python pbit_grande.py --bench         # solo velocita'
    python pbit_grande.py --frustrato 0.3 # quanto frustrare

Dipendenze: solo numpy.
"""
import argparse, time
import numpy as np


# ------------------------------------------------------------
# PROBLEMI
# ------------------------------------------------------------

def piantato(n, inst, rng, frustrazione=0.0):
    """Istanze con soluzione piantata.

    frustrazione = 0   -> minimo dimostrabile, pari a -0.5*sum(w)
    frustrazione > 0   -> frazione di legami capovolti, minimo ignoto
    """
    s = rng.choice([-1.0, 1.0], size=(inst, n))
    w = np.abs(rng.normal(0, 1, size=(inst, n, n)))
    w = (w + np.transpose(w, (0, 2, 1))) / 2
    for k in range(inst):
        np.fill_diagonal(w[k], 0.0)

    J = s[:, :, None] * s[:, None, :] * w

    if frustrazione > 0:
        flip = rng.random((inst, n, n)) < frustrazione
        flip = np.triu(flip, 1)
        flip = flip | np.transpose(flip, (0, 2, 1))
        J = np.where(flip, -J, J)
        e_min = None                      # ignoto
    else:
        e_min = -0.5 * w.sum(axis=(1, 2))  # dimostrabile

    return J, s, e_min


RIF_REPS, RIF_SWEEPS = 16, 250   # metro di paragone fisso


def energie(M, J):
    """M: (inst, rep, n) -> energia di ogni replica di ogni istanza."""
    return -0.5 * np.einsum('irj,ijk,irk->ir', M, J, M)


# ------------------------------------------------------------
# RETE DI P-BIT VETTORIZZATA
# ------------------------------------------------------------

def pbit_vett(J, reps, sweeps, rng, alpha=0.0,
              b0=0.5, b1=5.0, scambio=True):
    """Gemelli accoppiati, tutte le istanze in parallelo.

    J     : (inst, n, n)
    reps  : numero di gemelli per istanza
    sweeps: spazzate per gemello
    """
    inst, n, _ = J.shape
    betas = np.geomspace(b0, b1, reps)[None, :]          # (1, reps)
    M = rng.choice([-1.0, 1.0], size=(inst, reps, n))

    best = energie(M, J).min(axis=1)
    aggiornamenti = 0

    for _ in range(sweeps):
        for i in rng.permutation(n):
            # campo su tutte le istanze e tutti i gemelli insieme
            campo = np.einsum('irj,ij->ir', M, J[:, :, i])
            ingresso = alpha * M[:, :, i] + (1 - alpha) * campo
            p = np.tanh(betas * ingresso)
            r = rng.uniform(-1, 1, size=p.shape)
            M[:, :, i] = np.where(p > r, 1.0, -1.0)
            aggiornamenti += inst * reps

        E = energie(M, J)
        best = np.minimum(best, E.min(axis=1))

        if scambio and reps > 1:
            # scambio di stato tra gemelli adiacenti (parallel tempering)
            for k in range(reps - 1):
                d = (betas[0, k] - betas[0, k + 1]) * (E[:, k] - E[:, k + 1])
                acc = (d >= 0) | (rng.uniform(size=inst) < np.exp(np.minimum(d, 0)))
                if acc.any():
                    tmp = M[acc, k].copy()
                    M[acc, k] = M[acc, k + 1]
                    M[acc, k + 1] = tmp
                    e_tmp = E[acc, k].copy()
                    E[acc, k] = E[acc, k + 1]
                    E[acc, k + 1] = e_tmp

    return best, aggiornamenti


# ------------------------------------------------------------
# TEST
# ------------------------------------------------------------

def test_piantato(n, inst, reps, sweeps, seed):
    rng = np.random.default_rng(seed)
    J, s, e_min = piantato(n, inst, rng)

    t0 = time.perf_counter()
    best, upd = pbit_vett(J, reps, sweeps, rng)
    dt = time.perf_counter() - t0

    esatti = np.isclose(best, e_min, rtol=1e-9).sum()
    scarto = np.mean((best - e_min) / np.abs(e_min))

    print(f"  n={n:5d}  istanze={inst:3d}  gemelli={reps:2d}  "
          f"spazzate={sweeps:3d}")
    print(f"     minimo esatto trovato : {esatti}/{inst}")
    print(f"     scarto medio          : {scarto:+.4%}")
    print(f"     tempo                 : {dt:.2f} s"
          f"   ({upd/dt/1e3:.0f} mila aggiornamenti/s)")
    return dt, upd


def test_frustrato(n, inst, reps, sweeps, f, seed):
    rng = np.random.default_rng(seed)
    J, s, _ = piantato(n, inst, rng, frustrazione=f)

    # riferimento FISSO: non dipende da reps/sweeps, cosi' configurazioni
    # diverse si possono confrontare tra loro sullo stesso metro
    rif, _ = pbit_vett(J, RIF_REPS, RIF_SWEEPS, rng)

    t0 = time.perf_counter()
    best, upd = pbit_vett(J, reps, sweeps, rng)
    dt = time.perf_counter() - t0

    pari = (best <= rif + 1e-9).sum()
    scarto = np.mean((best - rif) / np.abs(rif))

    print(f"  n={n:5d}  frustrazione={f:.0%}  gemelli={reps:2d}  "
          f"spazzate={sweeps:3d}   (riferimento fisso: "
          f"{RIF_REPS}x{RIF_SWEEPS})")
    print(f"     pari al riferimento   : {pari}/{inst}")
    print(f"     scarto dal riferimento: {scarto:+.4%}")
    print(f"     tempo                 : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0,
                    help="una sola taglia, invece della scaletta")
    ap.add_argument("--inst", type=int, default=20)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--sweeps", type=int, default=40)
    ap.add_argument("--frustrato", type=float, default=0.5)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    taglie = [a.n] if a.n else [50, 100, 200]

    print()
    print("=" * 60)
    print("TEST 1 — PIANTATO  (il minimo vero e' dimostrabile)")
    print("=" * 60)
    for n in taglie:
        test_piantato(n, a.inst, a.reps, a.sweeps, a.seed)
        print()

    if a.bench:
        return

    print("=" * 60)
    print("TEST 2 — FRUSTRATO  (il minimo vero NON si conosce)")
    print("=" * 60)
    for n in taglie:
        test_frustrato(n, a.inst, a.reps, a.sweeps, a.frustrato, a.seed)
        print()


if __name__ == "__main__":
    main()
