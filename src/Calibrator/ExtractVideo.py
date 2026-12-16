#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import sys
import time
import argparse
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.extend([HERE, os.path.dirname(HERE)])  
from gstreamPipeline import get_gstreamer_pipeline



def get_writer_pipeline(out_path, W=1920, H=720, fps=30):
    """Pipeline GStreamer para ESCRIBIR usando compresión por hardware (NVENC)"""
    return (
        f"appsrc ! video/x-raw, format=BGR ! queue ! videoconvert ! video/x-raw, format=BGRx ! "
        f"nvvidconv ! nvv4l2h264enc bitrate=6000000 insert-sps-pps=true ! "
        f"h264parse ! qtmux ! filesink location={out_path}"
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="video_campo", help="Nombre del archivo de salida (sin extensión)")
    ap.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), default=(1920, 1080),
                        help="resolucion del video de salida (W H)")
    args = ap.parse_args()
    # 1920 x 1080, 1280 x 720, 640 x 480
    W, H =  args.size[0], args.size[1]
    FPS = 30.0
    
    out_dir = "./Street_Cam"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.out}.mp4")

    print("[INIT] Inicializando sensor de cámara CSI...")
    cap = cv2.VideoCapture(get_gstreamer_pipeline("camera", W, H), cv2.CAP_GSTREAMER)
    
    if not cap.isOpened():
        print("[ERROR] No se pudo acceder a la cámara.")
        sys.exit(1)

    # Purgar frames iniciales
    for _ in range(15):
        cap.read()
        time.sleep(0.03)

    # CRÍTICO: Usar GStreamer para escribir, no el CPU
    writer = cv2.VideoWriter(get_writer_pipeline(out_path, W, H, FPS), cv2.CAP_GSTREAMER, 0, FPS, (W, H))

    if not writer.isOpened():
        print("[ERROR] El hardware encoder falló al inicializar. Revisa el pipeline de escritura.")
        cap.release()
        sys.exit(1)

    print("========================================================")
    print(f"[REC] GRABANDO VIDEO ACELERADO POR HARDWARE EN: {out_path}")
    print("[REC] >>> PRESIONA CTRL+C PARA DETENER LA GRABACIÓN <<<")
    print("========================================================")

    frames_grabados = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            writer.write(frame)
            frames_grabados += 1
            
            if frames_grabados % 30 == 0:
                elapsed = time.time() - start_time
                print(f"  -> Grabando... {frames_grabados} frames ({elapsed:.1f} segundos) | {(frames_grabados/elapsed):.1f} FPS")

    except KeyboardInterrupt:
        print("\n[STOP] CTRL+C detectado. Guardando header del MP4...")

    finally:
        cap.release()
        writer.release() # Escribe el moov atom (header) del mp4
        elapsed = time.time() - start_time
        
        print("\n========================================================")
        print(f"[ÉXITO] Video finalizado: {out_path}")
        print(f"[METRICAS] {frames_grabados} frames reales en {elapsed:.1f} seg | FPS Promedio: {(frames_grabados/elapsed):.1f}")
        print("========================================================\n")

if __name__ == "__main__":
    main()