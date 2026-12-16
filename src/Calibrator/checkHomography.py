#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_homography.py - valida la ESCALA de la homografia con distancias que NO usaste al calibrar.

Con 4 puntos la H se ajusta EXACTO a tus clics: no hay redundancia, asi que ni el error de
reproyeccion ni zone_check.jpg detectan una medida mal escrita. Esta herramienta si.

Interactivo (PC con pantalla): haz clic en 2 puntos del SUELO cuya distancia real conoces
(extremos de una raya, dos conos, ancho de carril...). Imprime la distancia que da la H.
  python3 check_homography.py --video v.mov --frame 120 --homography H.json \
      --roi-world 4.8 9.7 --expect 3.0
Sin pantalla: --pairs x1,y1,x2,y2 [x1,y1,x2,y2 ...]

  --calib-size W H  resolucion de la imagen que usaste en ExtractROI (default: la de este frame)
  --expect M        distancia real (m) de los segmentos; muestra error % y el factor que lo corregiria
Teclas: u = deshacer ultimo par | q / ESC = salir
"""
import argparse
import sys

import cv2
import numpy as np
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vehicle.speedEstimator import load_homography, scale_homography, zone_polygon


def world(H, p):
    v = H.dot(np.array([p[0], p[1], 1.0]))
    return v[:2] / v[2]


def report_pair(H, a, b, expect):
    wa, wb = world(H, a), world(H, b)
    d = float(np.linalg.norm(wb - wa))
    msg = "p1=(%d,%d) p2=(%d,%d) -> dX=%+.2f m  dY=%+.2f m | distancia segun H = %.2f m" % (
        a[0], a[1], b[0], b[1], wb[0] - wa[0], wb[1] - wa[1], d)
    if expect:
        msg += "\n      esperado %.2f m -> error %+.1f %% | factor que lo corregiria = %.3f" % (
            expect, 100.0 * (d - expect) / expect, expect / d if d > 0 else float("nan"))
    print(msg)
    return d


def sensitivity(H, p):
    """Metros que cambia la posicion en el suelo por 1 px de error en (vertical, horizontal)."""
    w0 = world(H, p)
    return (float(np.linalg.norm(world(H, (p[0], p[1] + 1)) - w0)),
            float(np.linalg.norm(world(H, (p[0] + 1, p[1])) - w0)))


def main():
    ap = argparse.ArgumentParser(description="Valida la escala de la homografia")
    ap.add_argument("--homography", required=True)
    ap.add_argument("--image", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--frame", type=int, default=0, help="frame del video a mostrar")
    ap.add_argument("--calib-size", type=int, nargs=2, metavar=("W", "H"), default=None)
    ap.add_argument("--roi-world", type=float, nargs=2, metavar=("ANCHO_M", "LARGO_M"), default=None)
    ap.add_argument("--expect", type=float, default=0.0,
                    help="distancia REAL (m) de los segmentos que vas a clicar, medida con cinta "
                         "(p.ej. el largo de una raya); muestra el error %% y el factor que lo corregiria")
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="x1,y1,x2,y2 ... sin GUI. Si NO das coordenadas se abre la ventana para hacer clic")
    a = ap.parse_args()

    img = None
    if a.image:
        img = cv2.imread(a.image)
    elif a.video:
        cap = cv2.VideoCapture(a.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
        ok, img = cap.read()
        img = img if ok else None
    if img is None and not a.pairs:
        sys.exit("[ERROR] da --image o --video (o --pairs x1,y1,x2,y2 sin GUI)")
    ih, iw = (img.shape[:2] if img is not None else (None, None))

    H = load_homography(a.homography)
    if a.calib_size and iw is not None:
        H = scale_homography(H, a.calib_size, (iw, ih))
        print("[H] calculada sobre %dx%d, reescalada al frame %dx%d" % (a.calib_size[0], a.calib_size[1], iw, ih))
    elif iw is not None:
        print("[H] frame %dx%d  (supuesto: la H se calculo sobre este mismo tamano; si no, usa --calib-size)" % (iw, ih))

    zone = zone_polygon(H, a.roi_world) if a.roi_world else None
    if zone is not None:
        print("\n[SENSIBILIDAD] cuanto cambia el suelo por 1 px de error (clic o caja del detector):")
        names = ["lejana-izq", "lejana-der", "cercana-der", "cercana-izq"]
        for nm, p in zip(names, zone):
            v, h = sensitivity(H, (float(p[0]), float(p[1])))
            print("   esquina %-12s (%4d,%4d): 1 px vertical = %5.1f cm | 1 px horizontal = %5.1f cm"
                  % (nm, p[0], p[1], 100 * v, 100 * h))
        print("   (si en el lado lejano 1 px son >10 cm, un error de 3-5 px al marcar mueve la escala mucho)")

    if a.pairs:
        print()
        for s in a.pairs:
            x1, y1, x2, y2 = [float(t) for t in s.split(",")]
            report_pair(H, (x1, y1), (x2, y2), a.expect)
        return

    # ---------------- interactivo ----------------
    state = {"pts": [], "pairs": []}
    win = "check_homography (u deshacer, q salir)"

    def draw():
        view = img.copy()
        if zone is not None:
            cv2.polylines(view, [zone.reshape(-1, 1, 2)], True, (255, 255, 0), 2)
        for (p1, p2, d) in state["pairs"]:
            cv2.line(view, p1, p2, (0, 255, 0), 2)
            cv2.putText(view, "%.2f m" % d, ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        for p in state["pts"]:
            cv2.circle(view, p, 6, (0, 0, 255), -1)
        cv2.imshow(win, view)

    def on_mouse(ev, x, y, flags, param):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        state["pts"].append((x, y))
        if len(state["pts"]) == 2:
            p1, p2 = state["pts"]
            state["pairs"].append((p1, p2, report_pair(H, p1, p2, a.expect)))
            state["pts"] = []
        draw()

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    draw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k in (27, ord("q"), ord("Q")):
            break
        if k in (ord("u"), ord("U")):
            if state["pts"]:
                state["pts"] = []
            elif state["pairs"]:
                state["pairs"].pop()
            draw()
    cv2.destroyAllWindows()
    ds = [d for (_, _, d) in state["pairs"]]
    if ds and a.expect:
        print("\n[RESUMEN] %d segmentos | media %.2f m | esperado %.2f m | factor medio %.3f"
              % (len(ds), float(np.mean(ds)), a.expect, a.expect / float(np.mean(ds))))


if __name__ == "__main__":
    main()