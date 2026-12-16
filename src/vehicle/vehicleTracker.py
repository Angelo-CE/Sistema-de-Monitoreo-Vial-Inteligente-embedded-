#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VehicleTracker.py - tracker IoU para vehiculos (Python 3.6)

Como TrackerIoU.Tracker pero: (1) predice la caja con la velocidad de cada track antes de
emparejar (un auto rapido se mueve y crece entre frames), (2) devuelve objetos Track en vez
de dicts y (3) trae la clase del detector.

  update(dets Nx6: x1,y1,x2,y2,conf,cls) -> (activos, muertos)
    activos: Track emparejados/creados en ESTE frame (hits >= min_hits)
    muertos: Track que superaron max_lost frames sin detecciones
"""
import numpy as np

from vehicle.trt_utils import iou_mat


class Track(object):
    def __init__(self, tid, box, cls, conf):
        self.id = tid
        self.box = np.asarray(box, dtype=np.float32)
        self.vel = np.zeros(4, dtype=np.float32)       # delta de coordenadas por frame
        self.cls = cls
        self.conf = conf
        self.hits = 1
        self.lost = 0


class VehicleTracker(object):
    def __init__(self, iou_thr=0.3, max_lost=8, min_hits=1):
        self.iou_thr, self.max_lost, self.min_hits = iou_thr, max_lost, min_hits
        self.tracks, self.next_id = [], 1

    def update(self, dets):
        boxes = dets[:, :4] if len(dets) else np.zeros((0, 4), np.float32)
        used_t, used_d = set(), set()

        if self.tracks and len(boxes):
            pred = np.array([t.box + t.vel * (t.lost + 1) for t in self.tracks], dtype=np.float32)
            m = iou_mat(pred, boxes)
            for f in np.argsort(-m, axis=None):
                ti, di = np.unravel_index(f, m.shape)
                if m[ti, di] < self.iou_thr:
                    break
                if ti in used_t or di in used_d:
                    continue
                used_t.add(ti)
                used_d.add(di)
                t = self.tracks[ti]
                nb = boxes[di]
                t.vel = 0.6 * t.vel + 0.4 * (nb - t.box) / float(t.lost + 1)
                t.box = nb.astype(np.float32)
                t.conf, t.cls = float(dets[di, 4]), int(dets[di, 5])
                t.hits += 1
                t.lost = 0

        matched = [self.tracks[i] for i in sorted(used_t)]
        dead, alive = [], []
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.lost += 1
            (dead if t.lost > self.max_lost else alive).append(t)
        self.tracks = alive

        for di in range(len(boxes)):
            if di not in used_d:
                t = Track(self.next_id, boxes[di], int(dets[di, 5]), float(dets[di, 4]))
                self.next_id += 1
                self.tracks.append(t)
                matched.append(t)
        return [t for t in matched if t.hits >= self.min_hits], dead