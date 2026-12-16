#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SpeedEstimator.py - homografia + velocidad (Python 3.6 / JetPack 4.6)

  load_homography    lee la H 3x3 del JSON de ExtractROI.py (imagen px -> mundo m)
  scale_homography   reescala H si se calculo sobre una imagen de otro tamano
  zone_polygon       poligono (px) de la zona de medicion, para dibujarla
  SpeedEstimator     velocidad segun Luvizon, Nassu & Minetto (IEEE T-ITS 2016), seccion VI,
                     mas un estimador "puerta a puerta" independiente para validar
"""
import json
import math
from collections import deque

import cv2
import numpy as np


 
# ====================================================================
# Homografia
# ====================================================================
def load_homography(path):
    """Acepta lo que guarda ExtractROI.py (lista 3x3) o un dict {"H": [[...]]}. Imagen(px) -> mundo(m)."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("H", data.get("homography"))
    H = np.array(data, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError("La homografia debe ser 3x3, llego %s" % (H.shape,))
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H
 
 
def scale_homography(H, from_size, to_size):
    """H se calculo sobre una imagen de from_size=(w,h); se usara con frames de to_size=(w,h)."""
    fw, fh = float(from_size[0]), float(from_size[1])
    tw, th = float(to_size[0]), float(to_size[1])
    if (fw, fh) == (tw, th):
        return H
    return H.dot(np.diag([fw / tw, fh / th, 1.0]))
 
 
def zone_polygon(H, roi_world):
    """Poligono (px) de la zona: rectangulo [0,W]x[0,L] del mundo llevado a la imagen."""
    W, L = roi_world
    world = np.float64([[0, 0], [W, 0], [W, L], [0, L]]).reshape(-1, 1, 2)
    img = cv2.perspectiveTransform(world, np.linalg.inv(H).astype(np.float64))
    return np.int32(img.reshape(-1, 2))
 
 
# ====================================================================
# Velocidad
# ====================================================================
class SpeedEstimator(object):
    """
    A) Estilo Luvizon (campo "speed"):
       Eq.8   punto de imagen -> plano de la calle con H
       Eq.9   v = H u(t) - H u(t - dt)       desplazamiento metrico
       Eq.10  s = ||v|| / dt                  velocidad instantanea
       - rechazo iterativo de outliers (3 sigma) y promedio sobre la region de medicion
       - factor S (0.9 en el paper por la altura de la placa)
       Adaptacion: se sigue UN punto por vehiculo (centro inferior del bbox, en el suelo, por
       eso S=1.0), el desplazamiento se mide entre muestras separadas `window` frames
       (window=1 = Eq.9 exacta) y dt sale de timestamps reales.
 
    B) Puerta a puerta (campo "speed_gate"), control independiente:
       tiempo que tarda el punto de contacto en ir de la linea Y=0 a la Y=L de la zona
       (interpolando el cruce entre frames). Solo existe si el vehiculo fue visto ANTES de
       entrar y DESPUES de salir de la zona. Es poco sensible al ruido del bbox.
       Si A y B coinciden, la calibracion y los timestamps estan bien.
 
    El factor S (= (Hc - h) / Hc) multiplica TODAS las velocidades: un punto a altura h sobre
    el suelo, visto por una camara a altura Hc, se proyecta en el suelo mas lejos del pie de la
    camara (homotecia) e infla las velocidades por Hc/(Hc-h). Con camara baja (~2 m) importa mucho.
    """
 
    def __init__(self, H, roi_world=None, margin=0.0, window=3, min_samples=4,
                 factor=1.0, std_stop=0.5):
        self.H = np.asarray(H, dtype=np.float64)
        self.roi = roi_world            # (ancho_m, largo_m) del rectangulo de calibracion
        self.margin = float(margin)     # tolerancia lateral (m) fuera del rectangulo
        self.k = max(1, int(window))
        self.min_samples = int(min_samples)
        self.factor = float(factor)
        self.std_stop = float(std_stop)
        self.s = {}
 
    # ---------------- geometria ----------------
    def to_world(self, x, y):
        v = self.H.dot(np.array([x, y, 1.0]))
        if abs(v[2]) < 1e-9:
            return None
        return v[0] / v[2], v[1] / v[2]
 
    def in_zone(self, X, Y):
        if self.roi is None:
            return True
        W, L = self.roi
        return (-self.margin <= X <= W + self.margin) and (0.0 <= Y <= L)
 
    # ---------------- actualizacion por frame ----------------
    def update(self, vid, ts, box):
        """Devuelve (X, Y, en_zona) del punto de contacto, o None si no proyecta."""
        return self.update_point(vid, ts, (box[0] + box[2]) / 2.0, box[3])
 
    def _state(self, vid):
        st = self.s.get(vid)
        if st is None:
            st = {"pts": deque(maxlen=300), "raw": deque(maxlen=3000), "inst": [], "speed": None, "fhist": {}}
            self.s[vid] = st
        return st
 
    def update_point(self, vid, ts, x, y):
        """Un punto de imagen por vehiculo (p.ej. centro inferior del bbox)."""
        st = self._state(vid)
        w = self.to_world(x, y)
        if w is None:
            return None
        X, Y = w
        st["raw"].append((ts, X, Y))
        inz = self.in_zone(X, Y)
        if not inz:
            return X, Y, False
        pts = st["pts"]
        pts.append((ts, X, Y))
        if len(pts) > self.k:
            t1, x1, y1 = pts[-1]
            t0, x0, y0 = pts[-1 - self.k]
            dt = t1 - t0
            if dt > 1e-6:
                st["inst"].append(math.hypot(x1 - x0, y1 - y0) / dt * 3.6)     # km/h
                if len(st["inst"]) >= self.min_samples:
                    st["speed"] = self._robust_mean(st["inst"]) * self.factor
        return X, Y, True
 
    def update_features(self, vid, ts, img_pts, ids):
        """
        Luvizon con FEATURES rigidas (KLT): img_pts Nx2 (px) e ids estables de cada feature.
        Por frame: velocidad instantanea de cada feature (Eq.9-10, separadas `window` frames),
        promedio con rechazo de outliers; luego promedio sobre los frames dentro de la zona.
        La posicion del vehiculo (zona, puerta a puerta) es la MEDIANA de sus features.
        """
        st = self._state(vid)
        pts = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return None
        v = np.column_stack([pts, np.ones(len(pts))]).dot(self.H.T)
        ok = np.abs(v[:, 2]) > 1e-9
        if not ok.any():
            return None
        XY = v[ok, :2] / v[ok, 2:3]
        ids = np.asarray(ids)[ok]
        cX, cY = float(np.median(XY[:, 0])), float(np.median(XY[:, 1]))
        st["raw"].append((ts, cX, cY))
        fh = st["fhist"]
        for i, (X, Y) in zip(ids, XY):
            h = fh.get(int(i))
            if h is None:
                h = fh[int(i)] = deque(maxlen=self.k + 1)
            h.append((ts, float(X), float(Y)))
        if not self.in_zone(cX, cY):
            return cX, cY, False
        st["pts"].append((ts, cX, cY))
        sp = []
        for i in ids:
            h = fh[int(i)]
            if len(h) == self.k + 1:
                dt = h[-1][0] - h[0][0]
                if dt > 1e-6:
                    sp.append(math.hypot(h[-1][1] - h[0][1], h[-1][2] - h[0][2]) / dt * 3.6)
        if len(sp) >= 6:                       # el bbox no es solo auto: descartar features casi estaticas (fondo)
            ref = float(np.percentile(sp, 75))
            sp = [x for x in sp if x >= 0.5 * ref]
        if sp:
            st["inst"].append(self._robust_mean(sp) if len(sp) >= 3 else float(np.mean(sp)))
            if len(st["inst"]) >= self.min_samples:
                st["speed"] = self._robust_mean(st["inst"]) * self.factor
        return cX, cY, True
 
    def _robust_mean(self, vals):
        v = np.array(vals, dtype=np.float64)
        while len(v) > 2:
            m, s = v.mean(), v.std()
            if s < self.std_stop:
                break
            keep = np.abs(v - m) <= 3.0 * s
            if keep.all():
                break
            v = v[keep]
        return float(v.mean())
 
    # ---------------- puerta a puerta ----------------
    @staticmethod
    def _cross(raw, y_line, first):
        """(t, X) interpolados del primer/ultimo cruce de la linea Y=y_line."""
        found = None
        for (t0, X0, Y0), (t1, X1, Y1) in zip(raw[:-1], raw[1:]):
            d0, d1 = Y0 - y_line, Y1 - y_line
            if d0 != d1 and d0 * d1 <= 0:
                a = d0 / (d0 - d1)
                found = (t0 + a * (t1 - t0), X0 + a * (X1 - X0))
                if first:
                    return found
        return found
 
    def _gate(self, raw):
        if self.roi is None or len(raw) < 2:
            return None
        L = float(self.roi[1])
        y_first, y_last = raw[0][2], raw[-1][2]
        if y_first < 0 and y_last > L:          # sentido creciente
            a, b = 0.0, L
        elif y_first > L and y_last < 0:        # sentido decreciente
            a, b = L, 0.0
        else:
            return None                          # no se vio la travesia completa
        ca, cb = self._cross(raw, a, True), self._cross(raw, b, False)
        if ca is None or cb is None:
            return None
        dt = abs(cb[0] - ca[0])
        if dt < 1e-6:
            return None
        dist = math.hypot(L, cb[1] - ca[1])      # largo de zona + deriva lateral
        return dist / dt * 3.6 * self.factor, ca[0], cb[0]
 
    # ---------------- consultas ----------------
    def get(self, vid):
        st = self.s.get(vid)
        return None if st is None else st["speed"]
 
    def report(self, vid):
        """Resultado completo sin cerrar el vehiculo (para el reporte/validacion)."""
        st = self.s.get(vid)
        if st is None:
            return None
        g = self._gate(list(st["raw"]))
        return {"speed": st["speed"],
                "speed_median": float(np.median(st["inst"])) * self.factor if st["inst"] else None,
                "speed_gate": g[0] if g else None, "t_in": g[1] if g else None,
                "t_out": g[2] if g else None,
                "n_inst": len(st["inst"]), "n_zone": len(st["pts"]), "n_frames": len(st["raw"])}
 
    def last_inst(self, vid):
        st = self.s.get(vid)
        return st["inst"][-1] if st and st["inst"] else None
 
    def finish(self, vid):
        """Cierra el vehiculo: (velocidad_final, n_instantaneas, n_puntos_en_zona)."""
        st = self.s.pop(vid, None)
        if st is None:
            return None, 0, 0
        return st["speed"], len(st["inst"]), len(st["pts"])
 