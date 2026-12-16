# Sistema-de-Monitoreo-Vial-Inteligente-embedded-(Jetson Nano)

Sistema embebido que, con una sola cámara, **estima la velocidad de cada vehículo** y, cuando excede el límite, **lee su placa** y genera un parte (placa, velocidad y una foto pequeña). Todo se procesa en el propio dispositivo: los frames viven solo en memoria volátil y **lo único que se guarda en disco es el parte de los infractores**.

Proyecto de graduación de licenciatura · Autor: Angelo Ceciliano

| | |
|---|---|
| Plataforma | NVIDIA Jetson Nano 4 GB · JetPack 4.6 · Python 3.6 |
| Cámara | CSI (Arducam IMX219 8 MP) o un video grabado |
| Vehículos | YOLOv8n (TensorRT FP16, entrada 288×512) + tracker IoU |
| Velocidad | Homografía 3×3 (píxel → metro) sobre el punto de contacto del vehículo |
| Placas | YOLOv8n entrenado para placas de Costa Rica (TensorRT, 416) + LPRNet (PyTorch FP16) + votación |
| Salida | `partes.csv` + fotos del auto y de la placa |

---

## 1. Cómo funciona

### Arquitectura (3 hilos, productor–consumidor)

```mermaid
flowchart LR
    CAM["Cámara CSI / video<br/>(GStreamer)"] --> CAP

    subgraph H1["Hilo 1 · Captura"]
        CAP["capture_thread"]
    end

    CAP -- "cola de frames (máx. 2)" --> DET

    subgraph H0["Hilo principal · Vehículos y velocidad"]
        DET["YOLOv8n TensorRT<br/>detección"] --> TRK["Tracker IoU<br/>(ID por vehículo)"] --> SPD["Homografía H<br/>velocidad km/h"]
    end

    SPD -- "v > límite:<br/>recortes del auto" --> Q["cola de trabajos<br/>(máx. 4 pendientes)"]
    Q --> PD

    subgraph H2["Hilo 2 · Placas"]
        PD["YOLO de placas<br/>dentro del recorte"] --> OCR["LPRNet FP16<br/>+ CLAHE"] --> VOTE["Votación por posición<br/>ponderada por tamaño"]
    end

    VOTE --> OUT[("partes/<br/>partes.csv + fotos")]
```

- El hilo de captura **nunca bloquea** al de inferencia: con la cámara descarta el frame viejo si el sistema va lento; con un video **no descarta ningún frame** (la medición de velocidad no se puede dar el lujo de perderlos).
- La detección de placas **solo corre sobre infractores** y solo dentro del recorte del auto, no sobre el frame completo. Eso mantiene los FPS del flujo principal.

### Qué pasa con cada vehículo

```mermaid
flowchart TD
    A["Frame"] --> B["Detección de vehículos"]
    B --> C["Tracker: asigna / actualiza ID"]
    C --> D{"¿Punto de contacto<br/>dentro de la ROI?"}
    D -- No --> C
    D -- Sí --> E["Proyecta con H → metros<br/>velocidad instantánea (ventana de 3 frames)"]
    E --> F{"v > límite?"}
    F -- No --> G["Sigue midiendo"]
    F -- Sí --> H["ALERTA: manda recortes del auto<br/>al hilo de placas"]
    H --> I["Detecta placa → LPRNet → lectura cruda"]
    G --> J
    I --> J{"Vehículo sale / se pierde<br/>(8 frames sin detección)"}
    J --> K["Velocidad final = media robusta<br/>(rechazo de val atipicos)"]
    K --> L{"¿final > límite?"}
    L -- No --> M["Sin infracción<br/>(solo velocidades.csv)"]
    L -- Sí --> N["Voto de placa + parte:<br/>partes.csv, lecturas.csv, fotos"]
```

Detalles que conviene conocer:

- **Punto de medición:** centro de la base de la caja del vehículo (aprox. el contacto con el suelo, por eso no se aplica corrección de altura). La velocidad es el desplazamiento métrico entre muestras separadas 3 frames, dividido por el tiempo real (método de Luvizon, Nassu y Minetto, *IEEE T-ITS*, 2017), y solo cuenta mientras el vehículo está dentro de la ROI.
- **Tiempo:** con la cámara se usa el reloj del sistema; con un video, `frame / --fps`. **Por eso `--fps` debe ser el FPS real del video** (ver §3.4), o la velocidad sale escalada.
- **Lecturas de placa:** solo se aceptan placas con relación ancho/alto ≥ `--min-ratio` y ancho ≥ `--min-w` px. El auto debe verse con ancho ≥ `--veh-min-w` px para seguir enviando recortes (el primer recorte siempre se envía: es la evidencia).
- **Votación:** entre las lecturas del largo más común, cada posición se decide por voto ponderado por (ancho de placa)². Con `--vote-frac 0.8` solo votan las lecturas con ancho ≥ 80 % del máximo, es decir, las mejor resueltas.
- **Formato:** el parte indica si la placa cumple el patrón de Costa Rica (`ABC123` o `123456`). Una placa fuera de patrón se guarda igual, marcada como no válida.
- **Cierre seguro:** `Ctrl+C` termina los autos en curso, escribe los partes pendientes y libera la cámara. Un segundo `Ctrl+C` sale de inmediato.

---

## 2. Estructura del repositorio

```
.
├── src/
│   ├── main.py               # orquestador (este es el programa)
│   ├── telemetry.py          # muestreo 1 Hz: FPS, RAM, temperatura, GPU
│   ├── gstreamPipeline.py    # pipelines GStreamer (cámara CSI y video por hardware)
│   ├── plates/
│   │   ├── LPRnetOCR.py      # red LPRNet, CLAHE, decodificación CTC
│   │   ├── TrtPlates.py      # detector de placas (TensorRT)
│   │   └── trt_utils.py      # NMS / IoU
│   ├── vehicle/
│   │   ├── trtVehicle.py     # detector de vehículos (TensorRT)
│   │   ├── vehicleTracker.py # tracker IoU con predicción de movimiento
│   │   ├── speedEstimator.py # homografía y velocidad
│   │   └── trt_utils.py      # NMS / IoU
|   ├── tools/                # scripts de las pruebas de validación (§6)
│   └── Calibrator/           # herramientas de preparación (§3)
│       ├── ExtractFrame.py   # un frame desde la cámara
│       ├── ExtractVideo.py   # graba un video con la cámara
│       ├── ExtractROI.py     # 4 puntos + medidas reales → matriz H
│       ├── checkHomography.py# valida la escala de H con distancias conocidas
│       └── CameraCalib.py    # (opcional) distorsión del lente con tablero
├── models/for_jetson/
│   ├── yolov8n_288x512.engine
│   ├── plates_416.engine
│   └── lprnet_cr_best_v3.pth
├── Street_Cam/               # imágenes, videos y H.json de cada escena
│   └── Hmatrix/
```

Todos los comandos de este README se ejecutan **desde la raíz del repositorio**: las rutas de los modelos (`./models/...`) son relativas a ella.

---

## 3. Flujo de uso en la Jetson

```mermaid
flowchart LR
    A["1. Preparar<br/>entorno y modelos"] --> B["2. Capturar<br/>frame / video"]
    B --> C["3. Calibrar H<br/>(ExtractROI, en PC)"]
    C --> D["4. Validar H<br/>(checkHomography)"]
    D --> E["5. Ejecutar<br/>main.py"]
    E --> F["6. Revisar<br/>zone_check.jpg y partes/"]
    F -. "la cámara se movió<br/>o cambió el modo" .-> B
```

### 3.1 Preparar

Requisitos en la Jetson (JetPack 4.6 ya trae Python 3.6, TensorRT y OpenCV con GStreamer):

- PyTorch para JetPack 4.6 (el *wheel* de NVIDIA, no el de PyPI) y `numpy`.
- Los tres archivos de `models/3.0/`. **Los `.engine` de TensorRT dependen de la versión de TensorRT y de la GPU: deben generarse en la propia Jetson** (si se hicieron en otra, `TRTVehicles` falla al deserializar). Ejemplo, ajustando las rutas:
  ```bash
  /usr/src/tensorrt/bin/trtexec --onnx=yolov8n_288x512.onnx --saveEngine=models/3.0/yolov8n_288x512.engine --fp16
  ```
- Carpetas de trabajo y modo de máximo rendimiento (recomendado para que las mediciones sean reproducibles):
  ```bash
  mkdir -p Street_Cam/Hmatrix
  sudo nvpmodel -m 0 && sudo jetson_clocks
  ```

### 3.2 Capturar la escena (en la Jetson)

```bash
# Un frame de la cámara  ->  Street_Cam/carretera.jpg
python3 src/Calibrator/ExtractFrame.py --out carretera

# O un video (Ctrl+C para detener)  ->  Street_Cam/video_campo.mp4  (H.264)
python3 src/Calibrator/ExtractVideo.py --out video_campo --size 1920 1080
```

> (CUIDADO!!) **La resolución del frame de calibración debe ser la misma con la que se ejecuta `main.py`** (`--calib-size`, por defecto 1920×1080). `ExtractFrame.py` captura a **1280×720**; si calibras con ese frame, ejecuta con `--calib-size 1280 720`. Si prefieres trabajar a 1920×1080, saca el frame de un video grabado a esa resolución, por ejemplo:
> ```bash
> ffmpeg -ss 5 -i Street_Cam/video_campo.mp4 -frames:v 1 Street_Cam/carretera.png
> ```

### 3.3 Calibrar la homografía (en una PC con pantalla)

1. En la calle, mide con cinta un **rectángulo sobre el pavimento**: el ancho y el largo (metros). Entre más largo y mejor distribuido en la imagen, mejor.
2. Copia la imagen a la PC y ejecuta:
   ```bash
   python3 src/Calibrator/ExtractROI.py --source Street_Cam/carretera.jpg --out H_csi.json
   ```
3. Marca las 4 esquinas **en este orden**: superior izquierda → superior derecha → inferior derecha → inferior izquierda. `ENTER`, escribe ancho y largo reales y `ENTER`. Se guarda en `Street_Cam/Hmatrix/H_csi.json`.
4. Copia el JSON a la Jetson. **Anota el ancho × largo: son el `--roi-world` de §4.**

### 3.4 Validar la homografía

Con 4 puntos la H se ajusta *exactamente* a tus clics, así que el error de reproyección siempre sale ≈ 0 y **no detecta una medida mal escrita**. Valida la escala con distancias reales que **no** usaste para calibrar (una raya, el ancho de un carril, las dimensiones del auto con las llantas apoyadas en el suelo):

```bash
python3 src/Calibrator/checkHomography.py --video Street_Cam/video_campo.mp4 --frame 120 \
    --homography Street_Cam/Hmatrix/H_csi.json --roi-world 4.0 7.6 --expect 3.0
```

Haz clic en los dos extremos del segmento; imprime la distancia según H, el error en % y el factor que lo corregiría. También imprime cuántos centímetros pesa 1 px en cada esquina de la ROI (útil para entender dónde la medición es más sensible).

Para videos grabados con otra cámara (p. ej. un celular), comprueba además el códec y los FPS reales:

```bash
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,r_frame_rate -of csv=p=0 video.mov
# hevc,30/1  ->  --codec h265 --fps 30        h264,30/1  ->  --codec h264 --fps 30
```

### 3.5 Ejecutar

```bash
# Cámara CSI (ROI de 4.0 x 7.6 m, límite 50 km/h)
python3 src/main.py --source camera --limit 50 \
    --homography Street_Cam/Hmatrix/H_csi.json --roi-world 4.0 7.6

# Video grabado (ExtractVideo graba H.264; un .mov de iPhone suele ser HEVC = h265, el valor por defecto)
python3 src/main.py --source Street_Cam/video_campo.mp4 --codec h264 --fps 30 --limit 50 \
    --homography Street_Cam/Hmatrix/H_csi.json --roi-world 4.0 7.6 --out runs/prueba1
```

Al arrancar guarda `zone_check.jpg` (frame 15, cuando la cámara ya fijó la exposición) con la zona de la homografía dibujada y sus lados rotulados. **Revísalo siempre**: si la zona no cae sobre el pavimento que mediste, la H no es de esta cámara / resolución / modo de sensor (el programa avisa si la zona se sale del encuadre).

Mensajes de consola:

| Mensaje | Significado |
|---|---|
| `[FPS 24.3] vehiculos … ms \| tracker+velocidad … ms \| cola placas N` | rendimiento acumulado (cada `--stats-every` frames, sin contar el `--warmup`) |
| `[ALERTA] vehiculo 3 a 62 km/h` | la velocidad superó el límite; se empiezan a enviar recortes |
| `[VEH 4] 41 km/h (25 mph): ok` | pasó sin infracción |
| `[PARTE] vehiculo 3 \| 58.2 km/h \| placa BFF833 (valida) \| 11 lecturas` | parte generado |
| `[IDS] tracks=… \| con >=10 frames=…` | resumen de identidades (estabilidad del tracker) |

### 3.6 Revisar resultados

Cada corrida escribe en `--out` (por defecto `partes/`). **Usa una carpeta `--out` distinta por corrida**: `partes.csv`, `lecturas.csv` y `velocidades.csv` se *añaden* a lo existente; `telemetria.csv` y `tracks.csv` se sobrescriben.

| Archivo | Contenido |
|---|---|
| `partes.csv` | `fecha,vehiculo,velocidad_kmh,limite_kmh,placa,formato_valido,lecturas` |
| `<fecha>_veh<id>_<placa>_<kmh>kmh_auto.jpg` / `_placa.jpg` | foto del auto y mejor recorte de la placa (la de mayor ancho) |
| `lecturas.csv` | cada lectura cruda: `fecha,vehiculo,texto,ancho_placa_px` |
| `velocidades.csv` | **todos** los autos medidos: `fecha,vehiculo,velocidad_kmh,limite_kmh,infraccion` |
| `telemetria.csv` | 1 Hz: `t_s,frames,fps_1s,cola_frames,cola_placas,ram_usada_mb,rss_proceso_mb,temp_max_c,gpu_pct` |
| `tracks.csv` | `id,primer_frame,ultimo_frame,frames_activo` |
| `zone_check.jpg` | verificación visual de la calibración |

`velocidades.csv`, `telemetria.csv` y `tracks.csv` son datos de **evaluación**: en operación puedes desactivarlos con `--no-telemetry`.

<!--
Ejemplo de salida (agrega las imágenes del informe en docs/img/ y descomenta):
![zone_check](docs/img/zone_check.jpg)
![parte de ejemplo](docs/img/parte_ejemplo.jpg)
-->

---

## 4. Referencia de argumentos de `main.py`

**Obligatorios**

| Argumento | Descripción |
|---|---|
| `--source` | `camera` (CSI) o ruta de un video `.mp4` / `.mov` |
| `--homography` | JSON de la H **de esta cámara, resolución y modo de sensor** |
| `--roi-world ANCHO LARGO` | ancho × largo en metros del rectángulo con que se calibró la H |

**Operación**

| Argumento | Defecto | Descripción |
|---|---|---|
| `--limit` | 50 | límite de velocidad (km/h). `0` = todo vehículo genera parte (útil para probar el OCR) |
| `--calib-size W H` | 1920 1080 | resolución en que se calibró la H; es también la del pipeline |
| `--codec` | h265 | códec del video: `h264` o `h265` (la cámara lo ignora) |
| `--fps` | 30 | FPS **reales** del video (la cámara usa su propio reloj) |
| `--out` | `partes` | carpeta de salida |
| `--vehicles` / `--plates` | `models/3.0/…engine` | engines TensorRT |

**Ajuste fino**

| Argumento | Defecto | Descripción |
|---|---|---|
| `--veh-conf` | 0.35 | confianza mínima del detector de vehículos |
| `--plate-conf` | 0.45 | confianza mínima del detector de placas |
| `--veh-min-w` | 250 | ancho mínimo del auto (px) para seguir enviándole recortes |
| `--min-w` | 60 | ancho mínimo de la placa (px) para pasarla al OCR |
| `--min-ratio` | 1.1 | ancho/alto mínimo de una placa |
| `--read-every` | 1 | enviar un recorte cada N frames |
| `--max-reads` | 60 | máximo de recortes por auto |
| `--vote-frac` | 0.8 | solo votan las lecturas con ancho ≥ frac × máximo (0 = todas) |

**Pruebas y depuración**

| Argumento | Defecto | Descripción |
|---|---|---|
| `--loop` | 1 | veces que se reproduce el video (0 = infinito) |
| `--max-minutes` | 0 | detener tras N minutos reales (0 = sin límite) |
| `--no-telemetry` | – | no escribir `telemetria.csv`, `velocidades.csv` ni `tracks.csv` |
| `--save-video` | – | `.mp4` anotado (solo depuración: resta FPS) |
| `--stats-every` / `--warmup` | 100 / 30 | cada cuántos frames imprimir FPS / cuántos frames iniciales no cuentan |

---

## 5. Ajustes de la cámara CSI (variables de entorno)

`gstreamPipeline.py` acepta variables de entorno **sin tocar el código**; sin ellas el pipeline es el original (sensor 1280×720 a 30 FPS, reescalado a `--calib-size`).

| Variable | Efecto |
|---|---|
| `CSI_SENSOR=1920x1080` | resolución que se pide al sensor |
| `CSI_MODE=2` | modo de sensor explícito (lista: `gst-launch-1.0 nvarguscamerasrc ! fakesink`) |
| `CSI_FPS=30` | FPS |
| `CSI_EXP_MS=0.5,4` | rango de exposición (ms): limita el desenfoque de movimiento |
| `CSI_GAIN=10` | ganancia analógica máxima (compensa la exposición corta; más ruido) |
| `CSI_TNR=0` / `CSI_EE=0` | apaga la reducción de ruido temporal / el realce de bordes del ISP |

```bash
CSI_SENSOR=1920x1080 CSI_MODE=2 CSI_EXP_MS=0.5,3 CSI_GAIN=10 CSI_TNR=0 \
python3 src/main.py --source camera ...
```

> (CUIDADO!!) Cambiar el modo del sensor **cambia el campo de visión**: hay que repetir §3.2–3.4 (nuevo frame, nueva H, nueva validación). `cam_test.py` compara configuraciones (FPS, brillo, nitidez) sin correr todo el sistema.

---

## 6. Herramientas de validación (`tools/`)

Cada una corresponde a una prueba del plan de verificación del informe.

| Prueba | Herramienta | Uso |
|---|---|---|
| P-01 / P-07 rendimiento y estrés | `resumen_telemetria.py` | `python3 tools/resumen_telemetria.py runs/x/telemetria.csv --skip 30` → FPS (media, p5, mín.), pendiente de RAM, temperatura, colas |
| P-02 estabilidad de IDs | `tracks.csv` | `[IDS]` al final de la corrida; usa `--loop N` con un video de un solo auto |
| P-03(a) matemática de H | `test_homografia.py` | `python3 tools/test_homografia.py --homography H.json --roi-world 4.0 7.6 --calib-size 1920 1080` |
| P-03(b) escala de H | `medir_segmentos.py` | `python3 tools/medir_segmentos.py --homography H.json --video v.mp4 --frame 120 --roi-world 4.0 7.6` (2 clics por segmento + longitud real) |
| P-04 velocidad | `graficas.py velocidad` | velocidad estimada vs. referencia (CSV de tus pasadas) |
| P-05 / P-06 OCR | `eval_ocr.py` | `python3 tools/eval_ocr.py runs/20mph:BFF833 runs/42mph:BFF833 [--sweep] [--latex]` → placas exactas, CER, IC de Wilson |
| P-08 memoria | `fases_tegrastats.py` | ver abajo |
| Cámara | `cam_test.py` | captura PNG + FPS, brillo y nitidez por configuración |

Para el OCR, ejecuta cada video en su propia carpeta con `--limit 0` (así todo auto genera parte):

```bash
python3 src/main.py --source v20.mov --fps 30 --limit 0 --min-ratio 1.0 \
    --homography Street_Cam/Hmatrix/H_movil.json --roi-world 4.6 9.7 --out runs/20mph
```

**Perfilado de memoria (P-08).** `tegrastats` es una herramienta del sistema, no una librería: se lanza aparte.

```bash
# terminal 1 (deja ~1 min en reposo antes de lanzar main.py)
sudo tegrastats --interval 1000 --logfile runs/mem/tegrastats.log
# terminal 2
python3 src/main.py --source video.mp4 --loop 0 --max-minutes 3 ...
# al terminar, ~1 min más en reposo, Ctrl+C en la terminal 1
python3 tools/fases_tegrastats.py runs/mem/tegrastats.log --png fases.png
```

Separa solo el log en *reposo → carga de modelos → ejecución → posterior* y resume la RAM de cada fase. La RAM es **unificada** (CPU y GPU comparten los 4 GB), así que `tegrastats` y `/proc/meminfo` ya incluyen lo que usa la GPU.

---

## 7. Limitaciones conocidas

- **Memoria:** en ejecución el sistema ocupa ≈ 3.5 GB de los 3964 MB visibles (≈ 2.8 GB por encima del reposo, con picos de ≈ 92 % y algo de swap). Funciona, pero con poco margen: no ejecutes otros procesos pesados en la placa.
- **Velocidad:** la H es válida solo sobre el plano de la calle y dentro de la ROI; un píxel pesa más cuanto más lejos del lente (revisa la sensibilidad con `checkHomography.py`). Si la cámara se mueve o cambia el modo del sensor, hay que recalibrar. La referencia correcta para validar es la medición manual dentro de la misma ROI (distancia ÷ tiempo entre frames), **no** el velocímetro del auto, que por norma nunca marca de menos.
- **Distorsión del lente:** `CameraCalib.py` calcula los intrínsecos (`camera_calib.json`), pero **`main.py` no corrige la distorsión en ejecución**. La precisión actual se obtiene sin esa corrección.
- **OCR:** depende del tamaño de la placa en píxeles. Con placas por debajo de ≈ 60 px de ancho (típico de la cámara CSI a distancia) las lecturas se degradan; confusiones frecuentes: F↔P, B inicial perdida. `--min-w` y `--vote-frac` compensan parcialmente.
- **Formato de placa:** el patrón de validación (`REGEX_CR` en `main.py`) corresponde a Costa Rica; ajústalo para otro país.
- **Alcance de la evaluación:** pruebas en entorno controlado, con una cámara fija y una sola dirección de tráfico.

## 8. Problemas frecuentes

| Síntoma | Causa probable / solución |
|---|---|
| `No se pudo abrir la fuente` con la cámara | otro proceso la tiene abierta o Argus se colgó: `sudo systemctl restart nvargus-daemon` |
| `No se pudo abrir la fuente` con un video | el contenedor debe ser MP4/MOV y el `--codec` debe coincidir (compruébalo con `ffprobe`) |
| Todas las velocidades salen mal por un factor constante | `--fps` no es el FPS real del video, o `--roi-world` no es el rectángulo con que se calibró |
| La zona de `zone_check.jpg` no cae sobre el pavimento medido | H de otra resolución / modo de sensor: revisa `--calib-size` y repite §3.2–3.4 |
| `No se pudo deserializar … engine` | el `.engine` se generó con otra versión de TensorRT: regénéralo en esta Jetson |
| `[ERROR] no se pudo cargar placas/OCR` | falta `models/3.0/lprnet_cr_best_v3.pth` o se ejecutó fuera de la raíz del repositorio |
| Un video no mide ningún auto | la ROI no cubre la trayectoria, o `--veh-conf` es demasiado alta para ese video |

## 9. Referencias

- Luvizon, D. C., Nassu, B. T., Minetto, R. *A Video-Based System for Vehicle Speed Measurement in Urban Roadways.* IEEE Transactions on Intelligent Transportation Systems, vol. 18, 2017.
- Ultralytics YOLOv8 · NVIDIA TensorRT · LPRNet (Zherzdev & Gruzdev, 2018).

> Informe final del proyecto: *En proceso de publicarlo*.