#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
edge_simple.py - Sistema vial completo: vehiculos + velocidad + placas/OCR.

  Camara CSI : python3 src/edge_simple.py --source camera --limit 50 \
                   --homography Street_Cam/Hmatrix/H.json --roi-world 4.8 9.7
  Video      : python3 src/edge_simple.py --source video.mov --fps 30 --limit 50 --homography ... --roi-world ...

Flujo (3 hilos, productor-consumidor):
  [captura]    GStreamer -> cola de frames
  [principal]  YOLO vehiculos -> tracker -> velocidad (BBox-Luvizon). Si un auto pasa el limite,
               manda recortes del auto al hilo de placas.
  [placas]     YOLO placas DENTRO del recorte -> LPRNet -> votacion -> parte (fotos + partes.csv)

Ctrl+C = cierre seguro: termina los autos en curso, escribe los partes pendientes y libera la camara.
Un segundo Ctrl+C sale de inmediato.
"""
import argparse
import os
import queue
import re
import signal
import sys
import threading
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.extend([HERE, os.path.dirname(HERE)])          # funciona desde src/ o desde una subcarpeta
import plates.LPRnetOCR as ocr
from gstreamPipeline import get_gstreamer_pipeline
from plates.TrtPlates import TRTPlates

from vehicle.speedEstimator import SpeedEstimator, load_homography, zone_polygon
from vehicle.trtVehicle import TRTVehicles
from vehicle.vehicleTracker import VehicleTracker

# ====================================================================
# CONSTANTES
# ====================================================================
PAD = 0.08                                    # margen del recorte de la placa
MAX_CHARS = 6                                 # limite de caracteres (Costa Rica)
REGEX_CR = r"^[A-Z]{3}[0-9]{3}$|^[0-9]{6}$"   # formato valido de placa (ajustar si hace falta)
MPH = 0.621371
ZONE_CHECK_FRAME = 15                         # frame en que se guarda zone_check.jpg (la camara CSI tarda en fijar la exposicion)


# ====================================================================
# TELEMETRIA (1 muestra por segundo -> telemetria.csv)  [para las pruebas de rendimiento]
# ====================================================================
def _leer(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def sample_sys():
    """RAM unificada (CPU+GPU comparten los 4 GB), RSS del proceso, temperatura maxima y carga GPU (Jetson)."""
    mem = {}
    for line in _leer("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        if v:
            mem[k] = int(v.split()[0]) / 1024.0                   # kB -> MB
    usada = mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)
    rss = 0.0
    for line in _leer("/proc/self/status").splitlines():
        if line.startswith("VmRSS"):
            rss = int(line.split()[1]) / 1024.0
    temps = []                                                    # solo CPU y GPU: otras zonas (PMIC, fan-est) marcan valores fijos
    for i in range(12):
        tipo = _leer(f"/sys/class/thermal/thermal_zone{i}/type").strip().upper()
        if "CPU" in tipo or "GPU" in tipo:
            t = _leer(f"/sys/class/thermal/thermal_zone{i}/temp").strip()
            if t.lstrip("-").isdigit():
                temps.append(int(t) / 1000.0)
    gpu = _leer("/sys/devices/gpu.0/load").strip()                # 0-1000 en Jetson Nano
    return usada, rss, (max(temps) if temps else -1.0), (int(gpu) / 10.0 if gpu.isdigit() else -1.0)


class Telemetry:
    def __init__(self, path, frames, jobs):
        self.f = open(path, "w")
        self.f.write("t_s,frames,fps_1s,cola_frames,cola_placas,ram_usada_mb,rss_proceso_mb,temp_max_c,gpu_pct\n")
        self.frames, self.jobs = frames, jobs
        self.t0 = self.last = time.monotonic()
        self.n_last = 0

    def tick(self, n):
        now = time.monotonic()
        if now - self.last < 1.0:
            return
        usada, rss, temp, gpu = sample_sys()
        fps = (n - self.n_last) / (now - self.last)
        self.f.write(f"{now - self.t0:.1f},{n},{fps:.1f},{self.frames.qsize()},{self.jobs.qsize()},"
                     f"{usada:.0f},{rss:.0f},{temp:.1f},{gpu:.0f}\n")
        self.f.flush()
        self.last, self.n_last = now, n

    def close(self):
        self.f.close()


# ====================================================================
# HILO 1: CAPTURA (productor de frames)
# ====================================================================
def capture_thread(a, frames, stop):
    cw, ch = a.calib_size
    es_video = a.source != "camera"
    limite = a.max_minutes * 60.0 if a.max_minutes > 0 else None     # tope de tiempo REAL (pruebas de estres)
    t_ini = time.monotonic()
    n, vueltas, fin = 0, 0, False
    a.loops_done = 0
    while not stop.is_set() and not fin:
        cap = cv2.VideoCapture(get_gstreamer_pipeline(a.source, cw, ch, a.codec), cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            print(f"[ERROR] No se pudo abrir la fuente: {a.source}")
            stop.set()
            return
        n_vuelta = 0
        while not stop.is_set():
            if limite is not None and time.monotonic() - t_ini >= limite:
                fin = True
                break
            ok, frame = cap.read()
            if not ok:
                break
            ts = n / a.fps if es_video else time.monotonic()    # video: tiempo = frame/fps (sigue corriendo en cada vuelta)
            n += 1
            n_vuelta += 1
            if es_video:                                        # video: nunca descartar frames
                while not stop.is_set():
                    try:
                        frames.put((ts, frame), timeout=0.5)
                        break
                    except queue.Full:
                        pass
            else:                                               # camara: si vamos lentos, tirar el frame viejo
                if frames.full():
                    try:
                        frames.get_nowait()
                    except queue.Empty:
                        pass
                frames.put((ts, frame))
        cap.release()                                           # libera la camara (importante en la Jetson)
        if not es_video or fin or stop.is_set() or n_vuelta == 0:
            break
        vueltas += 1
        a.loops_done = vueltas
        if a.loop != 0 and vueltas >= a.loop:                   # --loop N: N reproducciones (0 = infinito)
            break
        print(f"[LOOP] vuelta {vueltas} completa ({n} frames, {(time.monotonic() - t_ini) / 60:.1f} min)")
    while not stop.is_set():                                    # avisar al consumidor que ya no hay mas frames
        try:
            frames.put(None, timeout=0.5)
            break
        except queue.Full:
            pass


# ====================================================================
# OCR (igual que plate_diag2.py)
# ====================================================================
def crop_box(frame, box, pad):
    x1, y1, x2, y2 = [int(v) for v in box]
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    c = frame[max(0, y1 - py):max(0, y2 + py), max(0, x1 - px):max(0, x2 + px)]
    return c.copy() if c.shape[0] >= 10 and c.shape[1] >= 10 else None


def load_ocr_fp16(device):
    m = ocr.LPRNet(num_classes=len(ocr.CHARS)).to(device)
    m.load_state_dict(torch.load(ocr.LPRNET_MODEL_PATH, map_location=device))
    m.eval()
    return m.half()


def read_plate(car, box, model, device):
    plate = crop_box(car, box, PAD)
    if plate is None:
        return "", None
    img = cv2.resize(ocr.preprocess_crop_clahe(plate), (94, 24))
    img = (img.astype(np.float32) - 127.5) / 128.0
    t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).unsqueeze(0).to(device).half()
    with torch.no_grad():
        text = ocr.decode_greedy(model(t))
    return text[:MAX_CHARS], plate


def vote(reads, frac=0.0):
    """Placa final: voto por posicion entre las lecturas del mismo largo, ponderado por (ancho de placa)^2.
    frac > 0: solo votan las lecturas con ancho >= frac * (ancho maximo): las mejor resueltas."""
    wmax = max(r["w"] for r in reads)
    reads = [r for r in reads if r["w"] >= frac * wmax]
    modal = max(set(len(r["text"]) for r in reads), key=lambda L: sum(1 for r in reads if len(r["text"]) == L))
    same = [r for r in reads if len(r["text"]) == modal]
    text = ""
    for pos in range(modal):
        peso = {}
        for r in same:
            peso[r["text"][pos]] = peso.get(r["text"][pos], 0.0) + r["w"] ** 2
        text += max(peso.items(), key=lambda kv: kv[1])[0]
    return text


def make_parte(a, rx, vid, speed, reads, car):
    """Cierra el paso de un auto: si de verdad excedio el limite, guarda el parte."""
    if speed is None or speed <= a.limit:
        print(f"[VEH {vid}] velocidad final {speed if speed is None else round(speed)} km/h <= limite: sin infraccion")
        return
    placa, valida, best = "NOLEIDA", False, None
    if reads:
        placa = vote(reads, a.vote_frac)
        valida = bool(rx.match(placa))
        best = max(reads, key=lambda r: r["w"])                 # la placa mas grande = la mejor foto
    base = os.path.join(a.out, f"{time.strftime('%Y%m%d_%H%M%S')}_veh{vid}_{placa}_{speed:.0f}kmh")
    foto = best["car"] if best else car
    if foto is not None:
        cv2.imwrite(base + "_auto.jpg", foto)
    if best:
        cv2.imwrite(base + "_placa.jpg", best["plate"])
    lec_path = os.path.join(a.out, "lecturas.csv")                 # cada lectura cruda (exactitud por caracter)
    nuevo_lec = not os.path.exists(lec_path)
    with open(lec_path, "a") as f:
        if nuevo_lec:
            f.write("fecha,vehiculo,texto,ancho_placa_px\n")
        for r in reads:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{vid},{r['text']},{r['w']:.0f}\n")
    csv_path = os.path.join(a.out, "partes.csv")
    nuevo = not os.path.exists(csv_path)
    with open(csv_path, "a") as f:
        if nuevo:
            f.write("fecha,vehiculo,velocidad_kmh,limite_kmh,placa,formato_valido,lecturas\n")
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{vid},{speed:.1f},{a.limit:.0f},{placa},{int(valida)},{len(reads)}\n")
    print(f"[PARTE] vehiculo {vid} | {speed:.1f} km/h ({speed * MPH:.1f} mph) | limite {a.limit:.0f} | "
          f"placa {placa} ({'valida' if valida else 'formato NO valido'}) | {len(reads)} lecturas")


# ====================================================================
# HILO 2: PLACAS (consumidor de recortes de autos)
# ====================================================================
def plate_worker(a, jobs, ready, stop):
    try:
        device = torch.device("cuda:0")
        det = TRTPlates(a.plates, conf=a.plate_conf)
        model = load_ocr_fp16(device)
    except Exception as e:
        print(f"[ERROR] no se pudo cargar placas/OCR: {e}")
        stop.set()
        ready.set()
        return
    rx = re.compile(REGEX_CR)
    reads, cars = {}, {}                          # vid -> lecturas / ultimo recorte del auto
    ready.set()
    while True:
        job = jobs.get()
        if job is None:
            break
        kind, vid = job[0], job[1]
        try:
            if kind == "read":                    # buscar la placa dentro del recorte del auto
                car = job[2]
                cars[vid] = car
                for d in det.detect(car):
                    w, h = float(d[2] - d[0]), float(d[3] - d[1])
                    if h == 0 or w / h < a.min_ratio or w < a.min_w:    # no parece placa o es muy chica
                        continue
                    text, plate = read_plate(car, d[:4], model, device)
                    if len(text) >= 4:
                        reads.setdefault(vid, []).append({"text": text, "w": w, "plate": plate, "car": car})
            else:                                 # "end": el auto termino su paso -> parte
                make_parte(a, rx, vid, job[2], reads.pop(vid, []), cars.pop(vid, None))
        except Exception as e:                    # un recorte malo nunca debe tumbar el hilo
            print(f"[PLACAS ERROR] {e}")


# ====================================================================
# DIBUJO (solo para --save-video)
# ====================================================================
def draw(frame, zone, tracks, est, flagged):
    cv2.polylines(frame, [zone.reshape(-1, 1, 2)], True, (255, 255, 0), 2)
    for t in tracks:
        x1, y1, x2, y2 = [int(v) for v in t.box]
        color = (0, 0, 255) if t.id in flagged else (0, 200, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, ((x1 + x2) // 2, y2), 6, (0, 0, 255), -1)
        v = est.get(t.id)
        cv2.putText(frame, f"#{t.id}" + (f" | {v:.0f} km/h" if v is not None else ""), (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def save_zone_check(frame, zone, roi_world, path):
    """Guarda un frame con la zona de la homografia dibujada, para verificar la calibracion."""
    img = frame.copy()
    h, w = img.shape[:2]
    ancho, largo = roi_world
    lados = [f"{ancho:.1f} m", f"{largo:.1f} m", f"{ancho:.1f} m", f"{largo:.1f} m"]   # lados 1-2, 2-3, 3-4, 4-1
    cv2.polylines(img, [zone.reshape(-1, 1, 2)], True, (255, 255, 0), 3)
    for i in range(4):
        p, q = zone[i], zone[(i + 1) % 4]
        cv2.circle(img, (int(p[0]), int(p[1])), 8, (0, 0, 255), -1)
        cv2.putText(img, str(i + 1), (int(p[0]) + 12, int(p[1]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        medio = (p + q) // 2
        cv2.putText(img, lados[i], (int(medio[0]), int(medio[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    cv2.putText(img, f"{w}x{h}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(path, img)
    print(f"[OK] zona de la homografia guardada en {path}")
    if any(not (0 <= x < w and 0 <= y < h) for x, y in zone):
        print(f"[AVISO] la zona se sale del encuadre ({w}x{h}): revisa que la H sea de ESTA camara y resolucion")


def make_sigint(stop):
    def handler(sig, frm):
        if stop.is_set():
            print("\n[KILL] segundo Ctrl+C: salida inmediata")
            os._exit(130)
        print("\n[STOP] Ctrl+C: cerrando de forma segura (otro Ctrl+C = salida inmediata)...")
        stop.set()
    return handler


# ====================================================================
# MAIN (hilo principal: vehiculos + tracker + velocidad)
# ====================================================================
def main():
    ap = argparse.ArgumentParser(description="Sistema vial completo: vehiculos + velocidad + placas/OCR")
    ap.add_argument("--source", required=True, help="'camera' (CSI) o ruta de un video")
    ap.add_argument("--codec", default="h265", choices=["h264", "h265"], help="codec del video (la camara lo ignora)")
    ap.add_argument("--limit", type=float, default=50.0, help="limite de velocidad (km/h)")
    ap.add_argument("--homography", required=True, help="JSON de la homografia de ESTA camara/resolucion")
    ap.add_argument("--roi-world", type=float, nargs=2, metavar=("ANCHO_M", "LARGO_M"), required=True)
    ap.add_argument("--calib-size", type=int, nargs=2, metavar=("W", "H"), default=(1920, 1080),
                    help="resolucion en la que se calibro la H (tambien la del pipeline)")
    ap.add_argument("--fps", type=float, default=30.0, help="FPS reales de un VIDEO (la camara usa su reloj)")
    ap.add_argument("--vehicles", default="./models/3.0/yolov8n_288x512.engine")
    ap.add_argument("--plates", default="./models/3.0/plates_416.engine")
    ap.add_argument("--veh-conf", type=float, default=0.35)
    ap.add_argument("--plate-conf", type=float, default=0.45)
    ap.add_argument("--veh-min-w", type=int, default=250, help="ancho minimo del auto (px) para leerle la placa")
    ap.add_argument("--min-w", type=int, default=60, help="ancho minimo de placa (px) para el OCR")
    ap.add_argument("--min-ratio", type=float, default=1.1, help="ancho/alto minimo de una placa")
    ap.add_argument("--read-every", type=int, default=1, help="mandar un recorte cada N frames")
    ap.add_argument("--max-reads", type=int, default=60, help="maximo de recortes por auto")
    ap.add_argument("--out", default="partes", help="carpeta de partes (fotos + partes.csv)")
    ap.add_argument("--save-video", default="", help="mp4 anotado (solo depuracion: resta FPS)")
    ap.add_argument("--vote-frac", type=float, default=0.8,
                    help="solo votan las lecturas con ancho >= frac * ancho maximo (0 = todas; 0.8 = las mejores)")
    ap.add_argument("--loop", type=int, default=1, help="veces que se reproduce el VIDEO (0 = infinito) [estres]")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="detener tras N minutos REALES (0 = sin limite)")
    ap.add_argument("--no-telemetry", action="store_true", help="no escribir <out>/telemetria.csv ni velocidades.csv")
    ap.add_argument("--stats-every", type=int, default=100, help="imprimir FPS cada N frames")
    ap.add_argument("--warmup", type=int, default=30, help="frames que no cuentan para el FPS")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    stop = threading.Event()
    signal.signal(signal.SIGINT, make_sigint(stop))

    # ---- inicializar ----
    H = load_homography(a.homography)
    zone = zone_polygon(H, a.roi_world)
    est = SpeedEstimator(H, roi_world=a.roi_world, window=3, min_samples=4)
    frames, jobs, ready = queue.Queue(maxsize=2), queue.Queue(), threading.Event()

    worker = threading.Thread(target=plate_worker, args=(a, jobs, ready, stop))
    worker.daemon = True
    worker.start()
    print(f"[INIT] vehiculos: {a.vehicles}")
    det = TRTVehicles(a.vehicles, conf=a.veh_conf)
    trk = VehicleTracker(iou_thr=0.3, max_lost=8)
    while not ready.wait(0.5):                    # esperar a que el hilo de placas cargue sus modelos
        if stop.is_set():
            break
    print(f"[RUN] fuente={a.source} | limite={a.limit:.0f} km/h ({a.limit * MPH:.0f} mph) | Ctrl+C para salir")

    capture = threading.Thread(target=capture_thread, args=(a, frames, stop))
    capture.daemon = True
    capture.start()

    writer = None
    if a.save_video:
        writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, tuple(a.calib_size))
    flagged = {}                                  # vid -> recortes enviados
    seen = {}                                     # id -> [primer frame, ultimo frame, frames activo]
    tele = None if a.no_telemetry else Telemetry(os.path.join(a.out, "telemetria.csv"), frames, jobs)
    vel_path = os.path.join(a.out, "velocidades.csv")      # TODOS los autos (no solo infractores)
    if not a.no_telemetry and not os.path.exists(vel_path):
        with open(vel_path, "w") as f:
            f.write("fecha,vehiculo,velocidad_kmh,limite_kmh,infraccion\n")
    n, t_start, t_det, t_trk, t_end = 0, None, 0.0, 0.0, None

    def finish(t):                                # un auto termino su paso
        rep = est.report(t.id)
        speed = rep["speed"] if rep else None
        if speed is not None and not a.no_telemetry:
            with open(vel_path, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{t.id},{speed:.1f},{a.limit:.0f},{int(speed > a.limit)}\n")
        if t.id in flagged:
            jobs.put(("end", t.id, speed))        # el hilo de placas arma el parte
        elif speed is not None:
            print(f"[VEH {t.id}] {speed:.0f} km/h ({speed * MPH:.0f} mph): ok")
        est.finish(t.id)

    try:
        while not stop.is_set():
            try:
                item = frames.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            ts, frame = item
            n += 1
            if n == ZONE_CHECK_FRAME:
                save_zone_check(frame, zone, a.roi_world, os.path.join(a.out, "zone_check.jpg"))

            t0 = time.perf_counter()
            active, dead = trk.update(det.detect(frame))
            t1 = time.perf_counter()
            for t in active:
                sv = seen.setdefault(t.id, [n, n, 0])
                sv[1] = n
                sv[2] += 1
                est.update(t.id, ts, t.box)
                v = est.get(t.id)
                if v is not None and v > a.limit and t.id not in flagged:
                    flagged[t.id] = 0
                    print(f"[ALERTA] vehiculo {t.id} a {v:.0f} km/h ({v * MPH:.0f} mph), limite {a.limit:.0f}")
                ancho = t.box[2] - t.box[0]
                if (t.id in flagged and flagged[t.id] < a.max_reads and jobs.qsize() < 4 and n % a.read_every == 0
                        and (ancho >= a.veh_min_w or flagged[t.id] == 0)):   # el 1er recorte siempre: es la evidencia
                    car = crop_box(frame, t.box, 0.05)
                    if car is not None:
                        jobs.put(("read", t.id, car))
                        flagged[t.id] += 1
            for t in dead:
                finish(t)
            t2 = time.perf_counter()

            if tele is not None:
                tele.tick(n)
            if writer is not None:
                draw(frame, zone, active, est, flagged)
                writer.write(frame)

            if n > a.warmup:                      # metricas
                t_start = t_start or t0
                t_det += t1 - t0
                t_trk += t2 - t1
                m = n - a.warmup
                if m % a.stats_every == 0:
                    fps = m / (time.perf_counter() - t_start)
                    print(f"[FPS {fps:.1f}] vehiculos {1000 * t_det / m:.1f} ms | tracker+velocidad "
                          f"{1000 * t_trk / m:.1f} ms | cola placas {jobs.qsize()} | alertas {len(flagged)}")
    finally:
        t_end = time.perf_counter()
        stop.set()                                # 1) parar la captura y liberar la camara
        limite = time.time() + 5.0
        while capture.is_alive() and time.time() < limite:
            try:
                frames.get_nowait()
            except queue.Empty:
                time.sleep(0.01)
        capture.join(timeout=1.0)
        for t in list(trk.tracks):                # 2) cerrar los autos que seguian en pantalla
            finish(t)
        jobs.put(None)                            # 3) esperar a que se escriban los partes pendientes
        worker.join(timeout=60)
        if writer is not None:
            writer.release()
        if tele is not None:
            tele.close()
        largos = sum(1 for v in seen.values() if v[2] >= 10)
        print(f"[IDS] tracks={len(seen)} | con >=10 frames={largos} | vueltas completas={getattr(a, 'loops_done', 0)}")
        if not a.no_telemetry:
            with open(os.path.join(a.out, "tracks.csv"), "w") as f:
                f.write("id,primer_frame,ultimo_frame,frames_activo\n")
                for k, v in sorted(seen.items()):
                    f.write(f"{k},{v[0]},{v[1]},{v[2]}\n")
        if t_start is not None and n > a.warmup:
            print(f"[FIN] {n - a.warmup} frames medidos | {(n - a.warmup) / (t_end - t_start):.1f} FPS promedio | "
                  f"{len(flagged)} alertas | partes en '{a.out}/'")
        else:
            print(f"[FIN] {n} frames | partes en '{a.out}/'")


if __name__ == "__main__":
    main()