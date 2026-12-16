#!/usr/bin/env python3
"""Resume partes/telemetria.csv: FPS (media, p5, min), RAM (pendiente MB/min), temperatura, colas.
Uso: python3 resumen_telemetria.py partes/telemetria.csv [--skip 30]   (--skip = segundos iniciales a ignorar)"""
import argparse
import csv

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--skip", type=float, default=30.0)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.csv)))
col = lambda k: np.array([float(r[k]) for r in rows])
t = col("t_s")
m = t >= a.skip
if m.sum() < 5:
    raise SystemExit("muy pocas muestras despues de --skip")
t, fps = t[m], col("fps_1s")[m]
ram, rss, temp, gpu = col("ram_usada_mb")[m], col("rss_proceso_mb")[m], col("temp_max_c")[m], col("gpu_pct")[m]
slope = lambda y: np.polyfit(t / 60.0, y, 1)[0]
print(f"duracion analizada : {(t[-1] - t[0]) / 60:.1f} min ({m.sum()} muestras)")
print(f"FPS                : media {fps.mean():.1f} | p5 {np.percentile(fps, 5):.1f} | min {fps.min():.1f}")
print(f"RAM unificada usada: media {ram.mean():.0f} MB | max {ram.max():.0f} MB | pendiente {slope(ram):+.2f} MB/min")
print(f"RSS del proceso    : max {rss.max():.0f} MB | pendiente {slope(rss):+.2f} MB/min")
if temp.max() > 0:
    print(f"Temperatura max    : {temp.max():.1f} C")
if gpu.max() >= 0:
    print(f"Carga GPU          : media {gpu.mean():.0f}% | max {gpu.max():.0f}%")
print(f"Cola de placas max : {col('cola_placas')[m].max():.0f} | cola de frames max: {col('cola_frames')[m].max():.0f}")