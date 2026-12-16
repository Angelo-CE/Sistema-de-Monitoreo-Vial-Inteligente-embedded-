#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
manual_speed.py - velocidad REAL de una pasada, medida a mano en el video.
SIN homografia, SIN detector, SIN velocimetro: solo una distancia conocida y los tiempos del video.

Idea: en el suelo hay dos referencias separadas una distancia que SI conoces (dos conos, dos rayas;
p.ej. los 10 m que mediste con Google o con cinta). Avanzas el video frame a frame y marcas el frame
en que una misma parte del auto (la llanta delantera, el borde del parachoques) cruza la referencia
A y despues la B. velocidad = distancia / (tB - tA), con los PTS reales del contenedor.
Es la verdad contra la que se juzgan los metodos automaticos de speed_test.py.

  python3 manual_speed.py --source v.mov --distance 10 --start 5.0 --end 8.0
Teclas:  d / a = +1 / -1 frame     w / s = +10 / -10 frames     SPACE = marcar (A y luego B)
         u = deshacer marca        q = salir
Sin pantalla: --marks FRAME_A FRAME_B   (indices que imprime el modo normal)
"""
import argparse
import sys

import cv2
import numpy as np

from videoTime import FfmpegReader, ffprobe_timestamps


def load_frames(path, ts, start, end, view_w):
    """Frames [start,end] s, reducidos al ancho view_w. Devuelve (lista de (idx, ts, img))."""
    cap = cv2.VideoCapture(path)
    ok, f0 = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("[ERROR] no se pudo leer %s" % path)
    h, w = f0.shape[:2]
    try:
        rd = FfmpegReader(path, w, h)
    except Exception as e:
        raise SystemExit("[ERROR] necesito ffmpeg para frames exactos (%s)" % e)
    out, i = [], 0
    while True:
        ok, fr = rd.read()
        if not ok:
            break
        if i < len(ts) and start <= ts[i] <= end:
            sc = view_w / float(w)
            out.append((i, ts[i], cv2.resize(fr, (view_w, int(h * sc)), interpolation=cv2.INTER_AREA)))
        i += 1
    rd.release()
    return out, i


def speed(distance, ta, tb):
    dt = abs(tb - ta)
    return distance / dt * 3.6, dt


def main():
    ap = argparse.ArgumentParser(description="Velocidad real medida a mano en el video")
    ap.add_argument("--source", required=True)
    ap.add_argument("--distance", type=float, required=True, help="distancia REAL entre las dos referencias (m)")
    ap.add_argument("--start", type=float, default=0.0, help="segundo desde el que cargar frames")
    ap.add_argument("--end", type=float, default=1e9, help="segundo hasta el que cargar frames")
    ap.add_argument("--view-width", type=int, default=1280)
    ap.add_argument("--marks", type=int, nargs=2, default=None, metavar=("FRAME_A", "FRAME_B"),
                    help="sin GUI: indices de frame de las dos marcas")
    a = ap.parse_args()

    ts = ffprobe_timestamps(a.source)
    if ts is None:
        raise SystemExit("[ERROR] ffprobe no devolvio timestamps (instala ffmpeg y ponlo en el PATH)")
    dts = np.diff(ts)
    print("[TS] %d frames | dt tipico %.1f ms (%.1f FPS) | dt max %.0f ms"
          % (len(ts), 1000 * np.median(dts), 1.0 / np.median(dts), 1000 * dts.max()))
    gaps = [i for i in range(len(dts)) if dts[i] > 3 * np.median(dts)]
    for i in gaps[:5]:
        print("[TS] HUECO de %.0f ms entre el frame %d (t=%.2f s) y el %d" % (1000 * dts[i], i, ts[i], i + 1))

    if a.marks:
        ia, ib = a.marks
        v, dt = speed(a.distance, ts[ia], ts[ib])
        print("frame %d (t=%.3f s) -> frame %d (t=%.3f s) | dt = %.3f s | %.1f m -> %.1f km/h"
              % (ia, ts[ia], ib, ts[ib], dt, a.distance, v))
        if any(dts[min(ia, ib):max(ia, ib)] > 3 * np.median(dts)):
            print("[AVISO] hay un hueco de tiempo entre las dos marcas: la medicion no es confiable")
        return

    frames, total = load_frames(a.source, ts, a.start, a.end, a.view_width)
    if not frames:
        raise SystemExit("[ERROR] no hay frames entre %.1f s y %.1f s" % (a.start, a.end))
    print("[OK] %d frames cargados (de %d). Marca A y luego B con SPACE." % (len(frames), total))

    win = "manual_speed  a/d: +-1  w/s: +-10  SPACE: marcar  u: deshacer  q: salir"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    pos, marks = 0, []
    while True:
        idx, t, img = frames[pos]
        view = img.copy()
        txt = "frame %d  t=%.3f s   marcas: %s" % (idx, t, ", ".join("%s=%d" % ("AB"[k], m[0]) for k, m in enumerate(marks)) or "-")
        cv2.putText(view, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if len(marks) == 2:
            v, dt = speed(a.distance, marks[0][1], marks[1][1])
            cv2.putText(view, "%.1f m en %.3f s = %.1f km/h" % (a.distance, dt, v), (12, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("d"):
            pos = min(len(frames) - 1, pos + 1)
        elif k == ord("a"):
            pos = max(0, pos - 1)
        elif k == ord("w"):
            pos = min(len(frames) - 1, pos + 10)
        elif k == ord("s"):
            pos = max(0, pos - 10)
        elif k == ord(" ") and len(marks) < 2:
            marks.append((idx, t))
            print("marca %s: frame %d  t=%.3f s" % ("AB"[len(marks) - 1], idx, t))
        elif k == ord("u") and marks:
            marks.pop()
    cv2.destroyAllWindows()
    if len(marks) == 2:
        v, dt = speed(a.distance, marks[0][1], marks[1][1])
        print("\nRESULTADO: frame %d -> %d | dt = %.3f s | %.1f m -> %.1f km/h"
              % (marks[0][0], marks[1][0], dt, a.distance, v))
        print("(error de +-1 frame: +-%.1f km/h)" % (v * (np.median(np.diff(ts)) / dt)))
        print("Compara con speed_test.py: usa este valor en --truth")


if __name__ == "__main__":
    main()