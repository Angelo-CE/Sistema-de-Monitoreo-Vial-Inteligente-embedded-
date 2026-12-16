#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_ocr.py - exactitud del OCR (P-05) a partir de lo que escribe edge_simple.py.

Cada corrida en SU PROPIA carpeta (--out) y con --limit bajo (0 = todo auto genera parte):
  python3 edge_simple.py --source v20.mov ... --limit 0 --min-ratio 1.0 --out runs/20mph
Luego:
  python3 eval_ocr.py runs/20mph:BFF833 runs/42mph:BFF833 runs/trasero1:ABC123 [--sweep] [--latex]

Por corrida: partes (placa votada) exactos, error de caracteres (CER = distancia de Levenshtein / largo real),
y lo mismo para cada lectura cruda (lecturas.csv). Al final, totales con intervalo de Wilson al 95 %.
--sweep: re-vota OFFLINE con --vote-frac 0, .5, .7, .8, .9, 1.0 para elegir el parametro SIN volver a correr.
"""
import argparse
import csv
import math
import os
import sys


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred, truth):
    return min(1.0, lev(pred, truth) / len(truth))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def vote(reads, frac=0.0):
    """Mismo voto que edge_simple.py: por posicion, lecturas del largo modal, peso (ancho)^2."""
    wmax = max(w for _, w in reads)
    reads = [(t, w) for t, w in reads if w >= frac * wmax]
    modal = max(set(len(t) for t, _ in reads), key=lambda L: sum(1 for t, _ in reads if len(t) == L))
    same = [(t, w) for t, w in reads if len(t) == modal]
    out = ""
    for pos in range(modal):
        peso = {}
        for t, w in same:
            peso[t[pos]] = peso.get(t[pos], 0.0) + w ** 2
        out += max(peso.items(), key=lambda kv: kv[1])[0]
    return out


def leer(d):
    partes, lecs = [], {}
    pp = os.path.join(d, "partes.csv")
    if os.path.exists(pp):
        partes = list(csv.DictReader(open(pp)))
    lp = os.path.join(d, "lecturas.csv")
    if os.path.exists(lp):
        for r in csv.DictReader(open(lp)):
            lecs.setdefault(r["vehiculo"], []).append((r["texto"], float(r["ancho_placa_px"])))
    return partes, lecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="carpeta:PLACA_REAL")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()

    tot = dict(pk=0, pn=0, rk=0, rn=0)
    cers_p, cers_r = [], []
    filas, datos = [], []
    for item in a.runs:
        d, _, truth = item.rpartition(":")
        if not d or not truth:
            sys.exit(f"formato: carpeta:PLACA  (recibido '{item}')")
        partes, lecs = leer(d)
        pk = sum(1 for p in partes if p["placa"] == truth)
        cp = [cer(p["placa"], truth) if p["placa"] != "NOLEIDA" else 1.0 for p in partes]
        rl = [t for v in lecs.values() for t, _ in v]
        rk = sum(1 for t in rl if t == truth)
        cr = [cer(t, truth) for t in rl]
        tot["pk"] += pk; tot["pn"] += len(partes); tot["rk"] += rk; tot["rn"] += len(rl)
        cers_p += cp; cers_r += cr
        filas.append((d, truth, pk, len(partes), sum(cp) / len(cp) if cp else float("nan"),
                      rk, len(rl), sum(cr) / len(cr) if cr else float("nan")))
        datos.append((d, truth, partes, lecs))
        if len(partes) == 0:
            print(f"[AVISO] {d}: sin partes (limite muy alto o nada detectado)")

    print(f"{'corrida':28s} {'real':8s} | partes exactos | CER partes | lecturas exactas | CER lecturas")
    for d, t, pk, pn, cp, rk, rn, cr in filas:
        print(f"{d:28s} {t:8s} | {pk:3d}/{pn:<3d}        | {100 * cp:6.1f} %   | {rk:3d}/{rn:<3d}          | {100 * cr:6.1f} %")
    lo, hi = wilson(tot["pk"], tot["pn"])
    lo2, hi2 = wilson(tot["rk"], tot["rn"])
    print(f"\nTOTAL partes exactos : {tot['pk']}/{tot['pn']}  IC95 Wilson [{100 * lo:.0f} %, {100 * hi:.0f} %]")
    print(f"TOTAL lecturas exactas: {tot['rk']}/{tot['rn']}  IC95 Wilson [{100 * lo2:.0f} %, {100 * hi2:.0f} %]")
    if cers_p:
        print(f"CER medio (partes): {100 * sum(cers_p) / len(cers_p):.1f} %   |   CER medio (lecturas crudas): "
              f"{100 * sum(cers_r) / max(1, len(cers_r)):.1f} %")
    print("(las lecturas de un mismo auto NO son independientes: el IC de lecturas es optimista)")

    if a.sweep:
        print("\nBarrido OFFLINE de --vote-frac (partes exactos entre vehiculos con lecturas):")
        for frac in (0.0, 0.5, 0.7, 0.8, 0.9, 1.0):
            k = n = 0
            for d, truth, partes, lecs in datos:
                for vid, rd in lecs.items():
                    n += 1
                    k += vote(rd, frac) == truth
            print(f"  frac={frac:.1f}: {k}/{n}")

    if a.latex:
        print("\n% filas LaTeX")
        for d, t, pk, pn, cp, rk, rn, cr in filas:
            nombre = os.path.basename(d.rstrip("/")).replace("_", "\\_")
            print("\\texttt{%s} & \\texttt{%s} & %d/%d & %.0f\\%% & %d/%d & %.0f\\%% \\\\ \\hline"
                  % (nombre, t, pk, pn, 100 * cp, rk, rn, 100 * cr))

if __name__ == "__main__":
    main()