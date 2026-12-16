from ast import Global

import cv2
import sys
import time
import argparse

"""
# NOTA: Ejecutar este script desde la JETSON
# python src/Calibrator/ExtractFrame.py --out nombre_carretera

Script para capturar un fotograma desde la cámara o un archivo de video 
desde la placa Jetson Nano.
@author: Angelo Ceciliano
@param: Verificar la posición de la cámara
@return: Guarda un fotograma maestro en la carpeta compartida
"""

#SOURCE = "camera" # Cambia a tu ruta de video MP4
#DEVICE = "GST" # CV2
W, H = 1280, 720

def get_pipeline(SOURCE, DEVICE, W=W, H=H):
    if DEVICE == "GST":
        if SOURCE == "camera":
            return cv2.VideoCapture(f"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=(int)1280, "
                    f"height=(int)720, framerate=(fraction)30/1 ! nvvidconv ! "
                    f"video/x-raw, width=(int){W}, height=(int){H}, format=(string)BGRx ! videoconvert ! "
                    f"video/x-raw, format=(string)BGR ! appsink drop=true max-buffers=1 sync=false")
        else:
            return cv2.VideoCapture(f"filesrc location={SOURCE} ! qtdemux ! queue ! h264parse ! nvv4l2decoder ! nvvidconv ! "
                    f"video/x-raw, width=(int){W}, height=(int){H}, format=(string)BGRx ! videoconvert ! "
                    f"video/x-raw, format=(string)BGR ! appsink drop=false max-buffers=2 sync=false")
    elif DEVICE == "CV2":
        return cv2.VideoCapture(SOURCE)
    else:
        raise ValueError("Dispositivo de captura no válido. Use 'GST' o 'CV2'.")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="carretera", help="Nombre del archivo de salida (sin extensión)")
    ap.add_argument("--source", default="camera", help="Fuente de video: 'camera' o ruta de archivo MP4")
    ap.add_argument("--inVideo", default="GST", help="Dispositivo de captura: 'GST' o 'CV2'")
    args = ap.parse_args()
    SOURCE = args.source
    DEVICE = args.inVideo

    W, H = 1280, 720

    print("[INIT] Inicializando sensor...")
    cap = get_pipeline(SOURCE, DEVICE, W, H)
    
    if not cap.isOpened():
        print("[ERROR] No se pudo acceder a la fuente de video.")
        sys.exit(1)
    
        # Purgar frames iniciales para estabilizar exposición óptica
    for _ in range(15):
        cap.read()
        time.sleep(0.03)
    
    ret, frame = cap.read()
    if ret:
        path = "./Street_Cam/"+args.out+".jpg"
        cv2.imwrite(path, frame)
        print(f"[ÉXITO] Fotograma maestro guardado en: {path}")
    else:
        print("[ERROR] Fotograma corrupto o vacío.")
    
    cap.release()


if __name__ == "__main__":
    main()
    