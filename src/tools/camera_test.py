#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cam_test.py - compara configuraciones de la camara CSI SIN correr todo el sistema.
Guarda un PNG (sin compresion) del frame N, y muestra: tamano real, FPS, brillo y nitidez (varianza del Laplaciano;
mayor = mas nitido, solo comparable entre capturas de la MISMA escena).

  # prueba estatica: una placa impresa (30 x 15 cm) a 5, 8 y 10 m, misma luz, misma posicion:
  python3 cam_test.py --out cam/actual.png
  CSI_SENSOR=1920x1080 CSI_MODE=2 python3 cam_test.py --out cam/1080_modo2.png
  CSI_SENSOR=1920x1080 CSI_MODE=2 CSI_EXP_MS=0.5,3 CSI_GAIN=10 CSI_TNR=0 python3 cam_test.py --out cam/1080_rapido.png
Luego pasa cada PNG por tu OCR (edge_plates.py sobre una imagen o el recorte a mano) y compara el ANCHO de la placa en px.
"""
import argparse
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.extend([HERE, os.path.dirname(HERE)])   
from gstreamPipeline import get_gstreamer_pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1920, help="resolucion de SALIDA (la que usa edge_simple)")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--warmup", type=int, default=60, help="frames para que se fije la exposicion")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--out", default="cam/captura.png")
    a = ap.parse_args()
    pipe = get_gstreamer_pipeline("camera", a.width, a.height)
    print("[PIPELINE]", pipe)
    cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        sys.exit("[ERROR] no se pudo abrir la camara")
    last, t0, n = None, None, 0
    while n < a.frames:
        ok, f = cap.read()
        if not ok:
            break
        n += 1
        if n == a.warmup:
            t0 = time.time()
        last = f
    cap.release()
    if last is None:
        sys.exit("[ERROR] sin frames")
    fps = (n - a.warmup) / (time.time() - t0) if t0 and n > a.warmup else float("nan")
    gris = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cv2.imwrite(a.out, last)
    print("[OK] %s | frame %dx%d | %.1f FPS | brillo medio %.0f | nitidez (var. Laplaciano) %.0f"
          % (a.out, last.shape[1], last.shape[0], fps, gris.mean(), cv2.Laplacian(gris, cv2.CV_64F).var()))


if __name__ == "__main__":
    main()