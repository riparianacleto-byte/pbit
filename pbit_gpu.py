#!/usr/bin/env python3
"""
=============================================================
PBIT GPU — versione per Colab / CuPy
=============================================================

Due modifiche rispetto a pbit_grande.py:

1) GIRA SU GPU SE C'E'.
   Prova a importare cupy; se non lo trova usa numpy e va
   avanti uguale. Lo stesso file funziona su Colab con GPU,
   sul PC e in Termux.

2) AGGIORNAMENTO A BLOCCHI.
   La versione vecchia aggiornava un p-bit alla volta: su GPU
   ogni p-bit diventa un lancio di kernel da pochi microsecondi
   di solo avvio, e la scheda resta mezza vuota. Qui gli spin si
   aggiornano a blocchi di BLOCCO alla volta.

   ATTENZIONE: dentro un blocco gli spin non si vedono tra loro,
   quindi blocchi grandi = piu' veloce ma meno fedele. Il valore
   giusto si misura, non si indovina: usa --confronta-blocchi.

Uso su Colab:
    !pip install cupy-cuda12x -q          # di solito e' gia' presente
    !python pbit_gpu.py --n 500 --reps 240 --sweeps 50
    !python pbit_gpu.py --confronta-blocchi

Uso in Termux o su PC: identico, usera' numpy da solo.
"""
import argparse, time

try:
    import cupy as xp
    GPU = True
except Exception:
    import numpy as xp
    GPU = False

import numpy as np


def rng_new(seed):
    return xp.random.default_rng(seed)


# ------------------------------------------------------------
# PROBLEMA
# ------------------------------------------------------------

def piantato(n, inst, rng, frustrazione=0.0):
    s = xp.where(rng.random((inst, n)) < 0.5, -1.0, 1.0)
    w = xp.abs(rng.standard_normal((inst, n, n)))
    w = (w + xp.transpose(w, (0, 2, 1))) / 2
    diag = xp.eye(n, dtype=bool)[None, :, :]
    w = xp.where(diag, 0.0, w)

    J = s[:, :, None] * s[:, None, :] * w

    if frustrazione > 0:
        f = rng.random((inst, n, n)) < frustrazione
        f = xp.triu(f, 1)
        f = f | xp.transpose(f, (0, 2, 1))
        J = xp.where(f, -J, J)
        return J, None

    return J, -0.5 * w.sum(axis=(1, 2))


def energie(M, J):
    return -0.5 * xp.einsum('irj,ijk,irk->ir', M, J, M)


# ------------------------------------------------------------
# SOLUTORE A BLOCCHI
# ------------------------------------------------------------

def pbit_gpu(J, reps, sweeps, rng, blocco=32, b0=0.5, b1=5.0, alpha=0.0):
    inst, n, _ = J.shape
    betas = xp.asarray(np.geomspace(b0, b1, reps))[None, :, None]  # (1,reps,1)
    M = xp.where(rng.random((inst, reps, n)) < 0.5, -1.0, 1.0)

    best = energie(M, J).min(axis=1)
    agg = 0

    for _ in range(sweeps):
        ordine = np.random.permutation(n)
        for p in range(0, n, blocco):
            idx = ordine[p:p + blocco]
            Jb = J[:, :, idx]                       # (inst, n, b)
            campo = xp.einsum('irj,ijb->irb', M, Jb)
            ing = alpha * M[:, :, idx] + (1 - alpha) * campo
            pr = xp.tanh(betas * ing)
            r = rng.random(pr.shape) * 2 - 1
            M[:, :, idx] = xp.where(pr > r, 1.0, -1.0)
            agg += inst * reps * len(idx)

        E = energie(M, J)
        best = xp.minimum(best, E.min(axis=1))

        if reps > 1:
            # scambio tra gemelli adiacenti, tutte le coppie in parallelo
            bet = betas[0, :, 0]
            d = (bet[:-1] - bet[1:])[None, :] * (E[:, :-1] - E[:, 1:])
            acc = (d >= 0) | (rng.random(d.shape) < xp.exp(xp.minimum(d, 0)))
            # applica a coppie alterne per non sovrapporre gli scambi
            for off in (0, 1):
                k = xp.arange(off, reps - 1, 2)
                if len(k) == 0:
                    continue
                a = acc[:, k]
                m1 = M[:, k, :].copy()
                m2 = M[:, k + 1, :].copy()
                sel = a[:, :, None]
                M[:, k, :] = xp.where(sel, m2, m1)
                M[:, k + 1, :] = xp.where(sel, m1, m2)
                e1 = E[:, k].copy(); e2 = E[:, k + 1].copy()
                E[:, k] = xp.where(a, e2, e1)
                E[:, k + 1] = xp.where(a, e1, e2)

    return best, agg


# ------------------------------------------------------------
# TEST
# ------------------------------------------------------------

def sync():
    if GPU:
        xp.cuda.Stream.null.synchronize()


def misura(J, e_min, reps, sweeps, blocco, rng, rif=None):
    sync(); t0 = time.perf_counter()
    best, agg = pbit_gpu(J, reps, sweeps, rng, blocco)
    sync(); dt = time.perf_counter() - t0

    rifer = e_min if e_min is not None else rif
    scarto = float(xp.mean((best - rifer) / xp.abs(rifer)))
    pari = int((best <= rifer + 1e-9).sum())
    return scarto, pari, dt, agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--inst", type=int, default=8)
    ap.add_argument("--reps", type=int, default=240)
    ap.add_argument("--sweeps", type=int, default=50)
    ap.add_argument("--blocco", type=int, default=32)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--confronta-blocchi", action="store_true")
    a = ap.parse_args()

    print()
    print("=" * 62)
    print(f"PBIT GPU   —   {'GPU (cupy)' if GPU else 'CPU (numpy)'}")
    print("=" * 62)

    rng = rng_new(a.seed)

    # 1) piantato: minimo dimostrabile, verifica che tutto sia corretto
    J, e_min = piantato(a.n, a.inst, rng)
    sc, pari, dt, agg = misura(J, e_min, a.reps, a.sweeps, a.blocco, rng)
    print(f"\npiantato  n={a.n} inst={a.inst} gemelli={a.reps} "
          f"spazzate={a.sweeps} blocco={a.blocco}")
    print(f"   minimo esatto: {pari}/{a.inst}   scarto {sc:+.4%}")
    print(f"   {dt:.2f} s   ({agg/dt/1e6:.1f} milioni di aggiornamenti/s)")

    # 2) frustrato con riferimento fisso
    Jf, _ = piantato(a.n, a.inst, rng, frustrazione=0.5)
    rif, _ = pbit_gpu(Jf, 16, 250, rng, a.blocco)
    sc, pari, dt, agg = misura(Jf, None, a.reps, a.sweeps, a.blocco, rng, rif)
    print(f"\nfrustrato n={a.n}   (riferimento fisso 16x250)")
    print(f"   pari o meglio: {pari}/{a.inst}   scarto {sc:+.4%}")
    print(f"   {dt:.2f} s   ({agg/dt/1e6:.1f} milioni di aggiornamenti/s)")

    # 3) quanto costa in qualita' il blocco grande
    if a.confronta_blocchi:
        print()
        print("-" * 62)
        print("blocco: velocita' contro fedelta'  (problema frustrato)")
        print(f"{'blocco':>7} {'scarto':>10} {'pari':>8} {'tempo':>8} {'Magg/s':>9}")
        for b in (1, 4, 16, 32, 64, 128):
            if b > a.n:
                continue
            sc, pari, dt, agg = misura(Jf, None, a.reps, a.sweeps, b, rng, rif)
            print(f"{b:7d} {sc:+9.4%} {pari:6d}/{a.inst} {dt:7.2f}s "
                  f"{agg/dt/1e6:8.1f}")
    print()


if __name__ == "__main__":
    main()
