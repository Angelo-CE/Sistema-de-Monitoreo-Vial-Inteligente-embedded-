#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
resumen_tegrastats.py - resume un log de tegrastats (Jetson Nano) para el perfilado de memoria/estres (P-08, P-07).

  # terminal 1 (antes de correr edge_simple; tegrastats es una HERRAMIENTA del sistema, no una libreria):
  sudo tegrastats --interval 1000 --logfile runs/estres/tegrastats.log
  # terminal 2: correr edge_simple ... ; al terminar, parar tegrastats con Ctrl+C (o: sudo tegrastats --stop)
  python3 resumen_tegrastats.py runs/estres/tegrastats.log [--skip 30] [--telemetria runs/estres/telemetria.csv]

Imprime: RAM usada (pico, media, pendiente MB/min), swap, carga de GPU, temperaturas (CPU, GPU, thermal) y
potencia de la placa (POM_5V_IN). Con --telemetria contrasta el pico de RAM con el de edge_simple.py.
Los campos de tegrastats cambian segun la version de JetPack: el parser es tolerante; si algo sale vacio,
mandame UNA linea del log.
"""
import argparse
import csv
import os
import re

import numpy as np

RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB(?: \(lfb (\d+)x(\d+)MB\))?")
RE_SWAP = re.compile(r"SWAP (\d+)/(\d+)MB")
RE_GPU = re.compile(r"GR3D_FREQ (\d+)%")
RE_TEMP = re.compile(r"\b([A-Za-z0-9_]+)@(-?\d+(?:\.\d+)?)C")
RE_PWR = re.compile(r"POM_5V_IN (\d+)/(\d+)")
RE_CPU = re.compile(r"CPU \[([^\]]*)\]")


def pendiente(t_s, y):
    return float(np.polyfit(np.asarray(t_s) / 60.0, y, 1)[0]) if len(y) >= 3 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--skip", type=float, default=1, help="segundos iniciales a ignorar (carga de modelos)")
    ap.add_argument("--interval", type=float, default=1.0, help="--interval de tegrastats en segundos")
    ap.add_argument("--telemetria", default="", help="telemetria.csv de edge_simple para contrastar la RAM")
    a = ap.parse_args()
    #os.makedirs(a.telemetria, exist_ok=True)

    ram, total, swap, gpu, pwr, lfb, cpu = [], [], [], [], [], [], []
    temps = {}
    for line in open(a.log, errors="ignore"):
        m = RE_RAM.search(line)
        if not m:
            continue
        ram.append(int(m.group(1)))
        total.append(int(m.group(2)))
        lfb.append(int(m.group(3)) * int(m.group(4)) if m.group(3) else np.nan)
        s = RE_SWAP.search(line)
        swap.append(int(s.group(1)) if s else 0)
        g = RE_GPU.search(line)
        gpu.append(int(g.group(1)) if g else np.nan)
        p = RE_PWR.search(line)
        pwr.append(int(p.group(1)) if p else np.nan)
        c = RE_CPU.search(line)
        if c:
            cargas = [int(x.split("%")[0]) for x in c.group(1).split(",") if "%" in x and x.split("%")[0].isdigit()]
            cpu.append(np.mean(cargas) if cargas else np.nan)
        for k, v in RE_TEMP.findall(line):
            temps.setdefault(k, []).append(float(v))
    n = len(ram)
    if n == 0:
        raise SystemExit("no encontre lineas con 'RAM x/yMB' en el log")
    t = np.arange(n) * a.interval
    k = t >= a.skip
    if k.sum() < 5:
        raise SystemExit("muy pocas muestras despues de --skip")
    ramk = np.array(ram, float)[k]
    tk = t[k]
    print(f"muestras: {n} ({n * a.interval / 60:.1f} min) | analizadas tras --skip: {k.sum()}")
    print(f"RAM total (unificada CPU+GPU): {total[0]} MB")
    print(f"RAM usada : pico {ramk.max():.0f} MB ({100 * ramk.max() / total[0]:.0f} %) | media {ramk.mean():.0f} MB | "
          f"pendiente {pendiente(tk, ramk):+.2f} MB/min")
    lf = np.array(lfb, float)[k]
    if not np.all(np.isnan(lf)):
        print(f"Mayor bloque libre (lfb): minimo {np.nanmin(lf):.0f} MB  (baja con la fragmentacion)")
    print(f"SWAP usado: pico {max(np.array(swap)[k]):.0f} MB")
    g = np.array(gpu, float)[k]
    if not np.all(np.isnan(g)):
        print(f"GPU (GR3D): media {np.nanmean(g):.0f} % | max {np.nanmax(g):.0f} %")
    if cpu:
        print(f"CPU (promedio de nucleos): media {np.nanmean(np.array(cpu)[k]):.0f} %")
    for nombre in ("CPU", "GPU", "thermal", "AO", "PLL"):
        if nombre in temps:
            v = np.array(temps[nombre])[k]
            print(f"Temp {nombre:7s}: media {v.mean():.1f} C | max {v.max():.1f} C")
    if "PMIC" in temps:
        print("(PMIC@100C es un valor fijo del chip: no es temperatura real, se ignora)")
    pw = np.array(pwr, float)[k]
    if not np.all(np.isnan(pw)):
        print(f"Potencia POM_5V_IN: media {np.nanmean(pw):.0f} mW | max {np.nanmax(pw):.0f} mW")

    if a.telemetria:
        filas = list(csv.DictReader(open(a.telemetria)))
        r = max(float(x["ram_usada_mb"]) for x in filas if float(x["t_s"]) >= a.skip)
        d = 100.0 * (r - ramk.max()) / ramk.max()
        print(f"\nContraste de RAM (pico): edge_simple {r:.0f} MB vs tegrastats {ramk.max():.0f} MB -> {d:+.1f} %")


if __name__ == "__main__":
    main()