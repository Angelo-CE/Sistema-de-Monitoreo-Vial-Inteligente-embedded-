#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fases_tegrastats.py - separa UN log de tegrastats en fases y resume la memoria de cada una. No necesita telemetria.csv.

  1) sudo tegrastats --interval 1000 --logfile runs/mem/tegrastats.log     (deja ~1 min en REPOSO)
  2) en otra terminal: python3 edge_simple.py ...  (carga los modelos y corre)
  3) cuando termine, deja ~1 min mas en reposo y para tegrastats (Ctrl+C)
  4) python3 fases_tegrastats.py runs/mem/tegrastats.log [--png fases.png] [--latex]

Fases (se detectan solas):
  reposo     antes de lanzar el programa (RAM base del sistema)
  carga      desde que la RAM empieza a subir hasta que la GPU trabaja de forma sostenida (carga y calentamiento/TensorRT)
  ejecucion  GPU activa de forma sostenida (el sistema procesando)
  posterior  despues de terminar (si la RAM vuelve a la base, el programa no dejo memoria retenida)
Si la deteccion falla, fuerza los limites en segundos:  --carga-desde 60 --ejec-desde 100 --ejec-hasta 400
"""
import argparse
import re
import sys
from datetime import datetime

import numpy as np

RE_TS = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)")
RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
RE_SWAP = re.compile(r"SWAP (\d+)/(\d+)MB")
RE_GPU = re.compile(r"GR3D_FREQ (\d+)%")
RE_TEMP = re.compile(r"\b([A-Za-z0-9_]+)@(-?\d+(?:\.\d+)?)C")
RE_PWR = re.compile(r"POM_5V_IN (\d+)/(\d+)")
RE_CPU = re.compile(r"CPU \[([^\]]*)\]")


def movavg(x, k):
    k = max(1, int(k))
    if k == 1 or len(x) < k:
        return np.asarray(x, float)
    xp = np.pad(np.asarray(x, float), (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(xp, np.ones(k) / k, "valid")


def leer(path):
    ts, ram, total, swap, gpu, cpu, pwr = [], [], [], [], [], [], []
    temps = {}
    for line in open(path, errors="ignore"):
        m = RE_RAM.search(line)
        if not m:
            continue
        t = RE_TS.match(line)
        ts.append(datetime.strptime(t.group(1), "%m-%d-%Y %H:%M:%S").timestamp() if t else np.nan)
        ram.append(int(m.group(1)))
        total.append(int(m.group(2)))
        s = RE_SWAP.search(line)
        swap.append(int(s.group(1)) if s else 0)
        g = RE_GPU.search(line)
        gpu.append(int(g.group(1)) if g else np.nan)
        c = RE_CPU.search(line)
        cargas = []
        if c:
            cargas = [int(x.split("%")[0]) for x in c.group(1).split(",") if x.split("%")[0].isdigit() and "%" in x]
        cpu.append(np.mean(cargas) if cargas else np.nan)
        p = RE_PWR.search(line)
        pwr.append(int(p.group(1)) if p else np.nan)
        row = {k: float(v) for k, v in RE_TEMP.findall(line)}
        for k in ("CPU", "GPU", "thermal"):
            temps.setdefault(k, []).append(row.get(k, np.nan))
    return (np.array(ts), np.array(ram, float), np.array(total, float), np.array(swap, float),
            np.array(gpu, float), np.array(cpu, float), np.array(pwr, float), {k: np.array(v) for k, v in temps.items()})


def detectar(a, t, ram, gpu, dt):
    """Devuelve (carga_desde, ejec_desde, ejec_hasta) como INDICES."""
    n = len(ram)
    g = movavg(np.nan_to_num(gpu), max(1, int(5 / dt)))
    act = np.where(g >= a.gpu_thr)[0]
    gap, minlen = int(a.gap / dt), int(a.min_run / dt)
    bloques, ini, prev = [], None, None
    for i in act:
        if ini is None:
            ini = prev = i
        elif i - prev > gap:
            bloques.append((ini, prev))
            ini = i
        prev = i
    if ini is not None:
        bloques.append((ini, prev))
    bloques = [b for b in bloques if b[1] - b[0] + 1 >= minlen]
    if not bloques:
        return None, None, None
    run_s, run_e = bloques[0][0], bloques[-1][1]
    graw = np.nan_to_num(gpu)
    while run_s < run_e and graw[run_s] < a.gpu_thr:       # el suavizado corre los bordes: ajustar con la GPU cruda
        run_s += 1
    while run_e > run_s and graw[run_e] < a.gpu_thr:
        run_e -= 1
    base = np.median(ram[: max(3, int(a.base_secs / dt))])
    bajo = np.where(ram[:run_s] <= base + a.rise_mb)[0]
    if len(bajo) == 0:
        load_s = 0
        print("[AVISO] la RAM ya estaba alta al inicio del log: no hay reposo previo (usa --carga-desde si lo conoces)")
    else:
        load_s = int(bajo[-1]) + 1
    return min(load_s, run_s), run_s, run_e


def pend(t, y):
    return float(np.polyfit(t / 60.0, y, 1)[0]) if len(y) >= 3 and (t[-1] - t[0]) >= 60 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--interval", type=float, default=1.0, help="--interval de tegrastats (s); si el log trae fecha se usa esa")
    ap.add_argument("--gpu-thr", type=float, default=30.0, help="% de GPU (suavizado) que cuenta como 'ejecutando'")
    ap.add_argument("--min-run", type=float, default=15.0, help="segundos seguidos de GPU activa para contar como ejecucion")
    ap.add_argument("--gap", type=float, default=15.0, help="huecos de GPU inactiva menores a esto no cortan la ejecucion")
    ap.add_argument("--base-secs", type=float, default=20.0, help="segundos iniciales para medir la RAM en reposo")
    ap.add_argument("--rise-mb", type=float, default=150.0, help="subida de RAM sobre el reposo que marca el inicio de la carga")
    ap.add_argument("--post-skip", type=float, default=10.0, help="segundos tras terminar que se ignoran (cierre del proceso)")
    ap.add_argument("--carga-desde", type=float, default=None)
    ap.add_argument("--ejec-desde", type=float, default=None)
    ap.add_argument("--ejec-hasta", type=float, default=None)
    ap.add_argument("--meseta", type=float, default=0.97,
                    help="la ejecucion empieza cuando la RAM llega a esta fraccion de su valor tipico (0.97 = 97 %%): "
                         "TensorRT sigue reservando memoria durante los primeros segundos con la GPU ya activa")
    ap.add_argument("--por-gpu", action="store_true", help="ejecucion = desde que la GPU trabaja (sin esperar la meseta de RAM)")
    ap.add_argument("--png", default="")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    if a.gpu_thr <= 0:
        sys.exit("--gpu-thr debe ser > 0 (con 0 TODO el log cuenta como 'ejecucion'). Para un log solo de reposo no hace falta: "
                 "si no hay GPU activa el script lo trata como reposo.")

    ts, ram, total, swap, gpu, cpu, pwr, temps = leer(a.log)
    n = len(ram)
    if n < 10:
        sys.exit("no encontre suficientes lineas 'RAM x/yMB' en el log")
    if not np.isnan(ts).any() and n > 2:
        t = ts - ts[0]
        dt = float(np.median(np.diff(t))) or a.interval
    else:
        dt = a.interval
        t = np.arange(n) * dt
    T = total[0]
    ls, rs_, re_ = detectar(a, t, ram, gpu, dt)
    sec2i = lambda s: int(np.clip(round(s / dt), 0, n - 1))
    if a.carga_desde is not None:
        ls = sec2i(a.carga_desde)
    if a.ejec_desde is not None:
        rs_ = sec2i(a.ejec_desde)
    if a.ejec_hasta is not None:
        re_ = sec2i(a.ejec_hasta)
    solo_reposo = rs_ is None or re_ is None
    if solo_reposo:
        print("[INFO] no hay GPU activa de forma sostenida: se trata TODO el log como REPOSO "
              "(si el programa si corrio, baja --gpu-thr o fuerza --ejec-desde/--ejec-hasta)")
        ls, rs_, re_ = n, n, n - 1
    ls = ls if ls is not None else 0
    if not solo_reposo and not a.por_gpu and a.ejec_desde is None:
        mid = rs_ + (re_ - rs_) // 2
        tipico = np.median(ram[mid:re_ + 1])
        sm = movavg(ram, max(1, int(3 / dt)))
        cand = np.where(sm[ls:re_ + 1] >= a.meseta * tipico)[0]
        if len(cand) and ls + int(cand[0]) > rs_:
            print("[INFO] la GPU ya trabaja desde t=%.0f s, pero la RAM solo llega a su meseta en t=%.0f s: "
                  "ese tramo cuenta como carga y calentamiento (usa --por-gpu para cortar por GPU)" % (t[rs_], t[ls + int(cand[0])]))
            rs_ = ls + int(cand[0])
    if not solo_reposo and (ls * dt < a.base_secs or (ram[:max(ls, 2)].max() - ram[:max(ls, 2)].min()) > 2 * a.rise_mb):
        print("[AVISO] no hay un reposo limpio al inicio del log (menos de %d s estables): la RAM en reposo NO es confiable. "
              "Deja ~1 min de tegrastats ANTES de lanzar el programa." % a.base_secs)
    post_ini = min(n, re_ + 1 + int(a.post_skip / dt))
    fases = [("reposo", 0, ls), ("carga y calentamiento", ls, rs_), ("ejecucion", rs_, re_ + 1), ("posterior", post_ini, n)]

    print("log: %d muestras (%.1f min) | RAM total %d MB | intervalo %.1f s" % (n, n * dt / 60, T, dt))
    print("\n%-17s %9s %6s | %-24s | %6s %6s | %6s | %7s" % ("fase", "t (s)", "dur", "RAM MB  media/min/max", "GPU %", "CPU %", "Swap", "Pot mW"))
    res = {}
    for nombre, i0, i1 in fases:
        if i1 - i0 < 2:
            print("%-17s  (sin datos)" % nombre)
            continue
        r = ram[i0:i1]
        res[nombre] = dict(mean=r.mean(), mn=r.min(), mx=r.max(), slope=pend(t[i0:i1], r), n=i1 - i0,
                           gpu=np.nanmean(gpu[i0:i1]), cpu=np.nanmean(cpu[i0:i1]), swap=swap[i0:i1].max(),
                           pw=np.nanmean(pwr[i0:i1]) if not np.all(np.isnan(pwr[i0:i1])) else float("nan"),
                           dur=(i1 - i0) * dt)
        x = res[nombre]
        print("%-17s %4.0f-%-4.0f %5.0fs | %7.0f %7.0f %7.0f   | %6.0f %6.0f | %6.0f | %7.0f" % (
            nombre, t[i0], t[i1 - 1], x["dur"], x["mean"], x["mn"], x["mx"], x["gpu"], x["cpu"], x["swap"], x["pw"]))

    print("\nLectura:")
    if solo_reposo and "reposo" in res:
        r = res["reposo"]
        print("  RAM en reposo: media %.0f MB | min %.0f | max %.0f (%.0f %% de %d MB) | libre %.0f MB" % (
            r["mean"], r["mn"], r["mx"], 100 * r["mean"] / T, T, T - r["mx"]))
        print("  Swap en uso: %.0f MB | CPU %.0f %% | GPU %.0f %%" % (r["swap"], r["cpu"], r["gpu"]))
        for k in ("CPU", "GPU", "thermal"):
            v = temps[k]
            if len(v) and not np.all(np.isnan(v)):
                print("  Temp %-7s: media %.1f C | max %.1f C" % (k, np.nanmean(v), np.nanmax(v)))
        if not np.all(np.isnan(pwr)):
            print("  Potencia POM_5V_IN: media %.0f mW | max %.0f mW" % (np.nanmean(pwr), np.nanmax(pwr)))
    if not solo_reposo and "reposo" in res:
        print("  RAM en reposo (base del sistema operativo): %.0f MB (%.0f %% de %d MB)" % (res["reposo"]["mean"], 100 * res["reposo"]["mean"] / T, T))
    if "carga y calentamiento" in res:
        c = res["carga y calentamiento"]
        print("  Carga y calentamiento: dura %.0f s, pico de RAM %.0f MB%s" % (
            c["dur"], c["mx"], " (+%.0f MB sobre el reposo)" % (c["mx"] - res["reposo"]["mean"]) if "reposo" in res else ""))
    if "ejecucion" in res:
        e = res["ejecucion"]
        print("  Ejecucion: RAM media %.0f MB, maxima %.0f MB (%.0f %% del total) | margen libre minimo %.0f MB" % (
            e["mean"], e["mx"], 100 * e["mx"] / T, T - e["mx"]))
        if "reposo" in res:
            print("  Costo en memoria del sistema (ejecucion - reposo): %.0f MB" % (e["mean"] - res["reposo"]["mean"]))
        if e["slope"] == e["slope"]:
            print("  Pendiente de RAM en ejecucion: %+.2f MB/min (%.0f s)" % (e["slope"], e["dur"]))
        else:
            print("  Pendiente de RAM: no se calcula (ejecucion < 60 s)")
        print("  Swap maximo en ejecucion: %.0f MB" % e["swap"])
        for k in ("CPU", "GPU", "thermal"):
            v = temps[k][rs_:re_ + 1]
            if len(v) and not np.all(np.isnan(v)):
                print("  Temp %-7s en ejecucion: media %.1f C | max %.1f C" % (k, np.nanmean(v), np.nanmax(v)))
        if not np.all(np.isnan(pwr[rs_:re_ + 1])):
            print("  Potencia POM_5V_IN en ejecucion: media %.0f mW | max %.0f mW" % (np.nanmean(pwr[rs_:re_ + 1]), np.nanmax(pwr[rs_:re_ + 1])))
    if "posterior" in res and "reposo" in res:
        d = res["posterior"]["mean"] - res["reposo"]["mean"]
        print("  Tras terminar: RAM %.0f MB (%+.0f MB vs el reposo previo)%s" % (
            res["posterior"]["mean"], d, "" if abs(d) < 150 else "  <- el programa dejo memoria sin liberar, o el sistema aun cachea"))

    if a.latex:
        print("\n% filas LaTeX: fase & duracion & RAM media & RAM max & GPU media & swap max")
        for nombre in ("reposo", "carga y calentamiento", "ejecucion", "posterior"):
            if nombre in res:
                x = res[nombre]
                print("%s & %.0f\\,s & %.0f\\,MB & %.0f\\,MB & %.0f\\%% & %.0f\\,MB \\\\ \\hline" % (
                    nombre, x["dur"], x["mean"], x["mx"], x["gpu"], x["swap"]))

    if a.png:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[AVISO] matplotlib no instalado: sin PNG")
            return
        fig, ax = plt.subplots(figsize=(10, 4.5))
        colores = {"reposo": "#9ecae1", "carga y calentamiento": "#fdd0a2", "ejecucion": "#c7e9c0", "posterior": "#dadaeb"}
        k = 0
        for nombre, i0, i1 in fases:
            if i1 - i0 >= 2:
                ax.axvspan(t[i0] / 60, t[i1 - 1] / 60, color=colores[nombre], alpha=0.35)
                ax.text((t[i0] + t[i1 - 1]) / 120, T * (0.03 + 0.07 * (k % 2)), nombre, ha="center", fontsize=8)
                k += 1
        ax.plot(t / 60, ram, color="#1b7837", lw=2.2, label="RAM usada (MB)")
        ax.axhline(T, color="#d62728", ls="--", lw=1.2, label="RAM total (%d MB)" % T)
        ax.set_ylim(0, T * 1.05)
        ax.set_xlabel("Tiempo (min)")
        ax.set_ylabel("RAM (MB)")
        ax.set_title("Linea verde = RAM usada. Las franjas de color son fases, no memoria.", fontsize=10)
        ax2 = ax.twinx()
        ax2.plot(t / 60, np.nan_to_num(gpu), color="#1f77b4", lw=0.8, alpha=0.8, label="GPU (%)")
        ax2.set_ylabel("GPU (%)", color="#1f77b4")
        ax2.set_ylim(0, 105)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=3)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(a.png, dpi=200)
        print("[OK]", a.png)


if __name__ == "__main__":
    main()