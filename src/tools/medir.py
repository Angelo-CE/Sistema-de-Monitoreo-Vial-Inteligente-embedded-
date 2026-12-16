#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
medir_segmentos.py - P-03(b): valida la ESCALA de la homografia con distancias reales que tu ya conoces.

Abre un frame, dibuja encima la zona de la H, y tu marcas segmentos con 2 clics. Para cada uno escribes la longitud
REAL (m) y el programa muestra la que da la H, el error en % y lo dibuja (verde <= tolerancia, rojo si no).
No importa ningun modulo tuyo: solo numpy, cv2 y el JSON de la H (pixel -> metro, el de ExtractROI).

  python3 medir_segmentos.py --homography H.json --image frame.png --roi-world 4.6 9.7
  python3 medir_segmentos.py --homography H.json --video v.mov --frame 120 --calib-size 1920 1080
  # sin pantalla (para probar): x1,y1,x2,y2,METROS_REALES
  python3 medir_segmentos.py --homography H.json --image frame.png --pairs 700,500,1200,500,4.6 --out m.png

Teclas:  clic, clic = un segmento -> escribe la longitud real en la ventana y ENTER (ENTER vacio = solo medir)
         u deshacer ultimo | z mostrar/ocultar la zona | s guardar | q o ESC salir (guarda al salir)
Reglas para que valga: los 2 puntos deben estar sobre el SUELO (rayas, bordes de acera, llantas apoyadas, conos),
con distancia real medida con cinta o Google Earth, y NO deben ser los 4 puntos de calibracion (esos dan error ~0).
Usa >= 3 segmentos: uno a lo LARGO de la via, uno a lo ANCHO y uno diagonal. La imagen debe tener la resolucion de calibracion.
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

VERDE, ROJO, AMARILLO, BLANCO = (60, 200, 60), (50, 50, 230), (0, 220, 255), (255, 255, 255)


def a_mundo(H, p):
    v = H.dot(np.array([p[0], p[1], 1.0]))
    return v[:2] / v[2]


class Medidor(object):
    def __init__(self, H, img, roi_world=None, tol=5.0):
        self.H, self.img, self.tol = H, img, tol
        self.segs = []            # dict(p1, p2, medida, real)
        self.pend = []            # puntos del segmento en curso
        self.texto = None         # None = no se esta escribiendo; str = longitud en edicion
        self.zona = None
        self.mostrar_zona = True
        if roi_world is not None:
            W, L = roi_world
            Hi = np.linalg.inv(H)
            esq = [a_mundo(Hi, c) for c in ((0, 0), (W, 0), (W, L), (0, L))]
            self.zona = np.array(esq, np.int32).reshape(-1, 1, 2)

    # ---- logica ----
    def clic(self, x, y):
        if self.texto is not None:
            return
        self.pend.append((int(x), int(y)))
        if len(self.pend) == 2:
            self.texto = ""

    def tecla(self, k):
        """Devuelve 'salir', 'guardar' o None."""
        if self.texto is not None:                      # escribiendo la longitud real
            if k in (13, 10):
                p1, p2 = self.pend
                real = None
                try:
                    real = float(self.texto.replace(",", ".")) if self.texto else None
                except ValueError:
                    real = None
                self.segs.append(dict(p1=p1, p2=p2, medida=float(np.linalg.norm(a_mundo(self.H, p2) - a_mundo(self.H, p1))), real=real))
                self.pend, self.texto = [], None
            elif k == 27:
                self.pend, self.texto = [], None
            elif k in (8, 127):
                self.texto = self.texto[:-1]
            elif ord("0") <= k <= ord("9") or k in (ord("."), ord(",")):
                self.texto += chr(k)
            return None
        if k in (ord("q"), ord("Q"), 27):
            return "salir"
        if k in (ord("s"), ord("S")):
            return "guardar"
        if k in (ord("u"), ord("U")):
            if self.pend:
                self.pend = []
            elif self.segs:
                self.segs.pop()
        if k in (ord("z"), ord("Z")):
            self.mostrar_zona = not self.mostrar_zona
        return None

    @staticmethod
    def error(seg):
        return None if not seg["real"] else 100.0 * (seg["medida"] - seg["real"]) / seg["real"]

    # ---- dibujo ----
    def render(self):
        im = self.img.copy()
        esc = max(1.0, im.shape[1] / 1280.0)
        grosor, fs = int(2 * esc), 0.6 * esc
        if self.zona is not None and self.mostrar_zona:
            cv2.polylines(im, [self.zona], True, AMARILLO, grosor)
        for i, s in enumerate(self.segs, 1):
            e = self.error(s)
            col = AMARILLO if e is None else (VERDE if abs(e) <= self.tol else ROJO)
            cv2.line(im, s["p1"], s["p2"], col, grosor)
            for p in (s["p1"], s["p2"]):
                cv2.circle(im, p, int(5 * esc), col, -1)
            etiqueta = "#%d H=%.2f m" % (i, s["medida"])
            if s["real"]:
                etiqueta += " | real %.2f m | %+.1f%%" % (s["real"], e)
            mid = ((s["p1"][0] + s["p2"][0]) // 2, (s["p1"][1] + s["p2"][1]) // 2 - int(8 * esc))
            cv2.putText(im, etiqueta, mid, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), grosor + 3)
            cv2.putText(im, etiqueta, mid, cv2.FONT_HERSHEY_SIMPLEX, fs, col, grosor)
        for p in self.pend:
            cv2.circle(im, p, int(6 * esc), AMARILLO, -1)
        if len(self.pend) == 1 and self.texto is None:
            msg = "clic en el 2do punto"
        elif self.texto is not None:
            msg = "Longitud REAL (m): %s_   [ENTER = aceptar, vacio = solo medir, ESC = cancelar]" % self.texto
        else:
            msg = "clic en el 1er punto | u deshacer | z zona | s guardar | q salir"
        cv2.rectangle(im, (0, 0), (im.shape[1], int(34 * esc)), (0, 0, 0), -1)
        cv2.putText(im, msg, (10, int(24 * esc)), cv2.FONT_HERSHEY_SIMPLEX, fs, BLANCO, max(1, grosor - 1))
        return im

    # ---- resumen ----
    def resumen(self):
        filas = []
        print("\n%3s %10s %12s %10s   %s" % ("#", "H (m)", "real (m)", "error", "px1 -> px2"))
        for i, s in enumerate(self.segs, 1):
            e = self.error(s)
            print("%3d %10.3f %12s %10s   %s -> %s" % (i, s["medida"], "-" if not s["real"] else "%.3f" % s["real"],
                                                      "-" if e is None else "%+.1f %%" % e, s["p1"], s["p2"]))
            filas.append((i, s, e))
        errs = [abs(e) for _, _, e in filas if e is not None]
        if errs:
            ok = sum(1 for x in errs if x <= self.tol)
            print("\nSegmentos con referencia: %d | error absoluto medio %.1f %% | maximo %.1f %% | dentro de +-%.0f %%: %d/%d"
                  % (len(errs), np.mean(errs), max(errs), self.tol, ok, len(errs)))
            # factor global que corregiria la escala (mediana de real/H)
            fac = np.median([s["real"] / s["medida"] for _, s, _ in filas if s["real"] and s["medida"] > 0])
            print("Factor de escala que corregiria la H (mediana real/H): %.3f  (si es ~1 la escala esta bien)" % fac)
        return filas


def guardar(med, out_png, out_csv):
    cv2.imwrite(out_png, med.render())
    filas = med.resumen()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "px1", "py1", "px2", "py2", "medida_H_m", "real_m", "error_pct"])
        for i, s, e in filas:
            w.writerow([i, s["p1"][0], s["p1"][1], s["p2"][0], s["p2"][1], "%.4f" % s["medida"],
                        "" if not s["real"] else "%.4f" % s["real"], "" if e is None else "%.2f" % e])
    print("\n[OK] imagen: %s | datos: %s" % (out_png, out_csv))
    print("\n%% filas LaTeX: segmento & real (m) & medida con H (m) & error (\\%)")
    for i, s, e in filas:
        if s["real"]:
            print("%d & %.2f & %.2f & %+.1f\\%% \\\\ \\hline" % (i, s["real"], s["medida"], e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--homography", required=True, help="JSON de la H (pixel -> metro)")
    ap.add_argument("--image", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--frame", type=int, default=15)
    ap.add_argument("--calib-size", type=int, nargs=2, default=(1920, 1080), metavar=("W", "H"))
    ap.add_argument("--roi-world", type=float, nargs=2, default=None, metavar=("ANCHO_M", "LARGO_M"))
    ap.add_argument("--tol", type=float, default=5.0, help="tolerancia del segmento en %% (criterio de P-03)")
    ap.add_argument("--pairs", nargs="*", default=None, help="x1,y1,x2,y2,metros_reales ... (sin ventana)")
    ap.add_argument("--out", default="medidas_h.png")
    a = ap.parse_args()

    H = np.array(json.load(open(a.homography)), dtype=np.float64)
    if a.image:
        img = cv2.imread(a.image)
    elif a.video:
        cap = cv2.VideoCapture(a.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
        ok, img = cap.read()
        img = img if ok else None
    else:
        sys.exit("pasa --image o --video")
    if img is None:
        sys.exit("[ERROR] no pude leer la imagen/video (si es HEVC en Windows, extrae un frame: "
                 "ffmpeg -i v.mov -vf \"select=eq(n\\,15)\" -vframes 1 frame.png)")
    cw, ch = a.calib_size
    if (img.shape[1], img.shape[0]) != (cw, ch):
        print("[INFO] la imagen es %dx%d y la H se calibro en %dx%d: la escalo para que los clics queden en coordenadas "
              "de calibracion (si el ENCUADRE no es el mismo, la H no aplica)" % (img.shape[1], img.shape[0], cw, ch))
        img = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)

    med = Medidor(H, img, a.roi_world, a.tol)
    out_csv = os.path.splitext(a.out)[0] + ".csv"

    if a.pairs:
        for tok in a.pairs:
            x1, y1, x2, y2, real = [float(v) for v in tok.split(",")]
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            med.segs.append(dict(p1=p1, p2=p2, medida=float(np.linalg.norm(a_mundo(H, p2) - a_mundo(H, p1))), real=real or None))
        guardar(med, a.out, out_csv)
        return

    win = "medir_segmentos"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, lambda ev, x, y, fl, pr: med.clic(x, y) if ev == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        cv2.imshow(win, med.render())
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            continue
        accion = med.tecla(k)
        if accion == "guardar":
            guardar(med, a.out, out_csv)
        elif accion == "salir":
            break
    cv2.destroyAllWindows()
    guardar(med, a.out, out_csv)


if __name__ == "__main__":
    main()