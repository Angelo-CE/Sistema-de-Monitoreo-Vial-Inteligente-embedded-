#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calib_camera.py - Calibracion de distorsion (intrinsecos) con tablero de ajedrez.
Compatible Python 3.6 (Jetson) y PC.

Flujo:
  1) PC:     python3 calib_camera.py pattern --out tablero.png
             -> abre tablero.png a PANTALLA COMPLETA (sin zoom raro, brillo medio, sin reflejos)
  2) Jetson: python3 calib_camera.py capture --out calib_imgs --n 25
             -> captura sola (headless) cuando ve el tablero en una pose NUEVA.
                Mueve/inclina la pantalla o la camara entre capturas: centro, esquinas,
                cerca, lejos, inclinado. Cubre sobre todo los BORDES del encuadre.
  3) Cualquiera: python3 calib_camera.py solve --dir calib_imgs
             -> camera_calib.json (K, dist, error) + undistort_preview.jpg

IMPORTANTE: calibra con la MISMA resolucion y modo de sensor que usas en produccion
(aqui 1280x720 desde nvarguscamerasrc, igual que edge_simple.py).

Uso en runtime (solo para el punto de contacto del vehiculo, barato):
  p = cv2.undistortPoints(np.float32([[[x, y]]]), K, dist, P=K)[0, 0]
  luego cv2.perspectiveTransform(... p ..., H)
El H debe haberse calculado sobre una imagen YA corregida (cv2.undistort(img, K, dist)).
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

CB_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE


def find_board(gray, cols, rows):
    """Detector clasico; si falla, el detector SB (mas robusto a blur/moire) si existe en tu OpenCV."""
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), CB_FLAGS)
    if found:
        return True, corners
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
        if found:
            return True, corners
    return False, None


def cmd_pattern(a):
    sq = a.px
    nx, ny = a.cols + 1, a.rows + 1            # cuadros = esquinas internas + 1
    board = np.zeros((ny * sq, nx * sq), np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                board[j * sq:(j + 1) * sq, i * sq:(i + 1) * sq] = 255
    canvas = np.full((ny * sq + 2 * sq, nx * sq + 2 * sq), 255, np.uint8)  # margen blanco
    canvas[sq:sq + ny * sq, sq:sq + nx * sq] = board
    cv2.imwrite(a.out, canvas)
    print("[OK] %s generado (%d x %d esquinas internas)." % (a.out, a.cols, a.rows))


def gst_camera(w, h):
    return ("nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=(int)1280, "
            "height=(int)720, framerate=(fraction)30/1 ! nvvidconv ! "
            "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! videoconvert ! "
            "video/x-raw, format=(string)BGR ! appsink drop=true max-buffers=1 sync=false" % (w, h))


def cmd_capture(a):
    os.makedirs(a.out, exist_ok=True)
    print("[CAPTURA] Abriendo camara (si se queda aqui: reinicia nvargus-daemon, ver README)...")
    cap = cv2.VideoCapture(gst_camera(a.width, a.height), cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la camara CSI.")
        sys.exit(1)
    print("[CAPTURA] Camara abierta. Muestra el tablero. Objetivo: %d poses distintas." % a.n)

    dbg = os.path.join(a.out, "debug_frame.png")   # PNG: solve solo lee *.jpg
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    feats, last, t0, last_msg = [], 0.0, time.time(), 0.0
    n_frames, n_analyzed, t_det_acc = 0, 0, 0.0

    try:
        while len(feats) < a.n and time.time() - t0 < a.timeout:
            ok, frame = cap.read()                  # siempre leer: vacia el buffer
            if not ok:
                continue
            n_frames += 1
            now = time.time()
            if now - last < a.interval:
                continue

            # deteccion RAPIDA sobre version reducida; luego se refina a resolucion completa
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
            td = time.time()
            found, corners = cv2.findChessboardCorners(small, (a.cols, a.rows), CB_FLAGS)
            t_det_acc += time.time() - td
            n_analyzed += 1

            if not found:
                if now - last_msg > 3:
                    sat = 100.0 * float((gray >= 250).mean())
                    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
                    cv2.imwrite(dbg, frame)
                    print("  ... sin tablero | frames %d | deteccion %.0f ms | brillo %.0f | "
                          "saturado %.0f%% | nitidez %.0f"
                          % (n_frames, 1000 * t_det_acc / max(1, n_analyzed), gray.mean(), sat, sharp))
                    print("      (mira %s: se ve el tablero ENTERO con margen blanco, nitido?)" % dbg)
                    last_msg = now
                continue

            corners = corners / a.scale                       # a coordenadas de imagen completa
            corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (11, 11), (-1, -1), crit)
            pts = corners.reshape(-1, 2)
            feat = (float(pts[:, 0].mean()), float(pts[:, 1].mean()),
                    float(np.sqrt(cv2.contourArea(cv2.convexHull(pts)))))
            similar = any(abs(feat[0] - p[0]) < a.min_move and abs(feat[1] - p[1]) < a.min_move
                          and abs(feat[2] - p[2]) / p[2] < 0.10 for p in feats)
            if similar:
                if now - last_msg > 3:
                    print("  ... pose muy parecida, muevelo/inclinalo")
                    last_msg = now
                continue
            cv2.imwrite(os.path.join(a.out, "calib_%03d.jpg" % len(feats)), frame)
            feats.append(feat)
            last = now
            print("  [%d/%d] capturada (centro %.0f,%.0f  escala %.0f)"
                  % (len(feats), a.n, feat[0], feat[1], feat[2]))
    except KeyboardInterrupt:
        print("\n[CAPTURA] Interrumpido por el usuario.")
    finally:
        cap.release()                                         # libera Argus siempre
    print("[FIN] %d imagenes en %s" % (len(feats), a.out))


def cmd_solve(a):
    objp = np.zeros((a.rows * a.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objpts, imgpts, names, size = [], [], [], None

    for p in sorted(glob.glob(os.path.join(a.dir, "*.jpg"))):
        gray = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        found, c = find_board(gray, a.cols, a.rows)
        if not found:
            print("  [skip] %s (sin tablero)" % os.path.basename(p))
            continue
        c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), crit)
        objpts.append(objp)
        imgpts.append(c)
        names.append(p)

    if len(objpts) < 10:
        print("[ERROR] Solo %d imagenes validas; necesitas >= 10 (ideal 20-25)." % len(objpts))
        sys.exit(1)

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpts, imgpts, size, None, None)

    errs = []
    for i in range(len(objpts)):
        proj, _ = cv2.projectPoints(objpts[i], rvecs[i], tvecs[i], K, dist)
        d = imgpts[i].reshape(-1, 2) - proj.reshape(-1, 2)
        errs.append(float(np.sqrt((d ** 2).sum(1).mean())))
    med = float(np.median(errs))
    for n, e in zip(names, errs):
        flag = "   <-- sospechosa, borrala y repite" if e > max(2 * med, 0.8) else ""
        print("  %s  %.3f px%s" % (os.path.basename(n), e, flag))

    w, h = size
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
    und = cv2.undistortPoints(corners, K, dist, P=K)
    shift = float(np.linalg.norm(und.reshape(-1, 2) - corners.reshape(-1, 2), axis=1).max())

    print("\n[RESULTADO] imagenes: %d | RMS OpenCV: %.3f px | error medio: %.3f px"
          % (len(objpts), rms, float(np.mean(errs))))
    print("            desplazamiento maximo en las esquinas por la distorsion: %.1f px" % shift)
    print("            (RMS < 0.5 px = muy bueno; < 1.0 = aceptable)")
    print("            dist = %s" % np.round(dist.ravel(), 5).tolist())

    with open(a.json, "w") as f:
        json.dump({"image_size": [w, h], "K": K.tolist(), "dist": dist.ravel().tolist(),
                   "rms": float(rms), "mean_err_px": float(np.mean(errs)),
                   "corner_shift_px": shift}, f, indent=2)
    print("[OK] %s guardado." % a.json)

    first = cv2.imread(names[0])
    cv2.imwrite("undistort_preview.jpg", np.hstack([first, cv2.undistort(first, K, dist)]))
    print("[OK] undistort_preview.jpg (izquierda original | derecha corregida)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True

    def board(p):
        p.add_argument("--cols", type=int, default=9, help="esquinas internas horizontales")
        p.add_argument("--rows", type=int, default=6, help="esquinas internas verticales")

    p = sub.add_parser("pattern"); board(p)
    p.add_argument("--out", default="tablero.png"); p.add_argument("--px", type=int, default=100)
    p.set_defaults(fn=cmd_pattern)

    p = sub.add_parser("capture"); board(p)
    p.add_argument("--out", default="calib_imgs"); p.add_argument("--n", type=int, default=25)
    p.add_argument("--width", type=int, default=1280); p.add_argument("--height", type=int, default=720)
    p.add_argument("--interval", type=float, default=1.0, help="segundos minimos entre capturas")
    p.add_argument("--min-move", type=float, default=50.0, help="px de cambio para contar como pose nueva")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--scale", type=float, default=0.5,
                   help="factor de reduccion para detectar rapido (1.0 = resolucion completa)")
    p.set_defaults(fn=cmd_capture)

    p = sub.add_parser("solve"); board(p)
    p.add_argument("--dir", default="calib_imgs")
    p.add_argument("--square", type=float, default=1.0,
                   help="lado del cuadro (cualquier unidad; para distorsion no importa)")
    p.add_argument("--json", default="camera_calib.json")
    p.set_defaults(fn=cmd_solve)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()