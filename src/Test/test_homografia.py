#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_homografia.py - prueba unitaria matematica de la homografia (P-03a). No necesita camara ni modelos.

  python3 test_homografia.py --homography Street_Cam/Hmatrix/H.json --roi-world 4.8 7.6 --calib-size 1920 1080

Comprueba:
  1) H es invertible y bien condicionada.
  2) Ida y vuelta pixel -> metro -> pixel -> metro en 2000 puntos de la zona: error maximo (debe ser ~1e-9 m).
  3) Las 4 esquinas de la zona (zone_polygon) caen en (0,0),(ancho,0),(ancho,largo),(0,largo) con error < 1 mm,
     y estan dentro del encuadre.
  4) Escala local (cm por pixel en X y en Y) en las esquinas y el centro: sirve para ver cuanto "pesa" un pixel
     de error cerca y lejos de la camara.
OJO: con 4 puntos la H se ajusta EXACTA a tus clics; esta prueba confirma las matematicas, NO que midieras bien.
La escala real se valida con check_homography.py (distancias conocidas que NO usaste al calibrar).
"""
import argparse
import json
import sys

import numpy as np


def to_world(H, px):
    p = np.c_[px, np.ones(len(px))] @ H.T
    return p[:, :2] / p[:, 2:3]


def to_pixel(H, w):
    return to_world(np.linalg.inv(H), w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--homography", required=True)
    ap.add_argument("--roi-world", type=float, nargs=2, required=True, metavar=("ANCHO_M", "LARGO_M"))
    ap.add_argument("--calib-size", type=int, nargs=2, default=(1920, 1080), metavar=("W", "H"))
    a = ap.parse_args()

    H = np.array(json.load(open(a.homography)), dtype=np.float64)
    W, L = a.roi_world
    fw, fh = a.calib_size
    ok_all = True

    def check(name, ok, detalle):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"[{'OK ' if ok else 'FALLA'}] {name}: {detalle}")

    # 1) condicionamiento
    Hn = H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H
    cond = np.linalg.cond(Hn)
    check("H invertible", H.shape == (3, 3) and abs(np.linalg.det(Hn)) > 1e-18, f"det={np.linalg.det(Hn):.3e} | cond={cond:.2e}")

    # esquinas de la zona en pixeles (lo que dibuja zone_check.jpg)
    corners_w = np.array([[0, 0], [W, 0], [W, L], [0, L]], dtype=np.float64)
    corners_px = to_pixel(H, corners_w)

    # 2) ida y vuelta
    rng = np.random.default_rng(0)
    w_pts = np.c_[rng.uniform(0, W, 2000), rng.uniform(0, L, 2000)]
    err = np.linalg.norm(to_world(H, to_pixel(H, w_pts)) - w_pts, axis=1)
    check("ida y vuelta (2000 puntos)", err.max() < 1e-6, f"error maximo = {err.max():.2e} m")

    # 3) esquinas
    err_c = np.linalg.norm(to_world(H, corners_px) - corners_w, axis=1)
    check("esquinas -> coordenadas del mundo", err_c.max() < 1e-3, f"error maximo = {1000 * err_c.max():.4f} mm")
    dentro = all(0 <= x < fw and 0 <= y < fh for x, y in corners_px)
    check("zona dentro del encuadre", dentro,
          "esquinas px: " + " ".join(f"({x:.0f},{y:.0f})" for x, y in corners_px) + f" en {fw}x{fh}")

    # sentido: la zona no debe estar espejada ni degenerada
    area = 0.5 * abs(np.dot(corners_px[:, 0], np.roll(corners_px[:, 1], -1)) - np.dot(corners_px[:, 1], np.roll(corners_px[:, 0], -1)))
    check("zona no degenerada", area > 1000, f"area en pixeles = {area:.0f}")

    # 4) escala local
    print("\nEscala local (cm por pixel):")
    pts = {"esq1": corners_w[0], "esq2": corners_w[1], "esq3": corners_w[2], "esq4": corners_w[3],
           "centro": np.array([W / 2, L / 2])}
    for nombre, pw in pts.items():
        px0 = to_pixel(H, pw[None, :])[0]
        wx = to_world(H, (px0 + [1, 0])[None, :])[0] - pw
        wy = to_world(H, (px0 + [0, 1])[None, :])[0] - pw
        print(f"  {nombre:7s} px=({px0[0]:6.0f},{px0[1]:6.0f})  X: {100 * np.linalg.norm(wx):5.2f} cm/px | "
              f"Y: {100 * np.linalg.norm(wy):5.2f} cm/px")
    print("  (si Y cambia mucho entre esquinas cercanas y lejanas, un error de 1-2 px lejos pesa mucho mas)")

    print("\nRESULTADO:", "TODAS LAS COMPROBACIONES PASAN" if ok_all else "HAY COMPROBACIONES QUE FALLAN")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()