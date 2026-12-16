import argparse
import json
import sys

import cv2
import numpy as np

"""
#NOTA: Ejecutar este script desde una computadora con acceso a la Jetson Nano
# python3 src/Calibrator/ExtractROI.py --source ./Street_Cam/carretera --out matriz_homografia.json
# Se guardará la matriz de homografía en un archivo JSON en la carpeta {PATH_CARPETA}.

Script para obtener la matriz de homografía a partir de 4 puntos seleccionados
y además su distancia real, desde una imagen de Carretera.

@author: Angelo Ceciliano
@param: Imagen de la carretera, 4 puntos de referencia y distancias reales
@return: Matriz de homografía guardada en un archivo JSON 

"""


PATH_CARPETA = "./Street_Cam/Hmatrix/"

WINDOW_NAME = "Calibracion"
POINT_LABELS = (
    "1. Superior izquierdo",
    "2. Superior derecho",
    "3. Inferior derecho",
    "4. Inferior izquierdo",
)


class CalibrationUI:
    def __init__(self, image):
        self.image = image
        self.points = []
        self.show_instructions = True

    def reset(self):
        self.points.clear()

    def draw(self):
        display = self.image.copy()

        for index, (x, y) in enumerate(self.points):
            cv2.circle(display, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(
                display,
                str(index + 1),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        if self.show_instructions:
            self.draw_instructions(display)

        return display

    def draw_instructions(self, image):
        lines = [
            "CALIBRACION: marque 4 puntos en este orden:",
            *POINT_LABELS,
            "I: mostrar/ocultar instrucciones",
            "R: reiniciar puntos | ENTER: continuar",
            "ESC/Q: cancelar",
        ]
        line_height = 25
        panel_height = line_height * len(lines) + 20
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (650, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, image, 0.35, 0, image)

        for index, line in enumerate(lines):
            cv2.putText(
                image,
                line,
                (20, 35 + index * line_height),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    def click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append([x, y])


def parse_args():
    parser = argparse.ArgumentParser(description="Obtiene una homografia desde 4 puntos de una imagen.")
    parser.add_argument(
        "--source",
        default="calibracion_vial.jpg",
        help="Ruta de la imagen que se va a calibrar.",
    )
    parser.add_argument(
        "--output",
        "--out",
        dest="output",
        default="matriz_homografia.json",
        help="Ruta del archivo JSON de salida.",
    )
    return parser.parse_args()


def read_measurements(ui):
    values = ["", ""]
    active_field = 0
    field_labels = ("Ancho real (metros)", "Largo real (metros)")

    while True:
        display = ui.draw()
        overlay = display.copy()
        cv2.rectangle(overlay, (10, 10), (680, 210), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.75, display, 0.25, 0, display)

        cv2.putText(
            display,
            "DISTANCIAS DEL PAVIMENTO",
            (25, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        for index, label in enumerate(field_labels):
            marker = ">" if index == active_field else " "
            text = f"{marker} {label}: {values[index]}"
            cv2.putText(
                display,
                text,
                (25, 82 + index * 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            display,
            "TAB/ENTER: siguiente | BACKSPACE: borrar | ESC: cancelar",
            (25, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            return None
        if key in (8, 127):
            values[active_field] = values[active_field][:-1]
        elif key in (9, 13, 10):
            if not values[active_field]:
                continue
            if active_field == 0:
                active_field = 1
            else:
                try:
                    measurements = tuple(float(value.replace(",", ".")) for value in values)
                except ValueError:
                    continue
                if all(np.isfinite(value) and value > 0 for value in measurements):
                    return measurements
        elif (ord("0") <= key <= ord("9")) or key in (ord("."), ord(",")):
            if key in (ord("."), ord(",")) and ("." in values[active_field] or "," in values[active_field]):
                continue
            values[active_field] += chr(key)


def main():
    args = parse_args()
    print("=== CALIBRADOR ESPACIAL ===")
    img = cv2.imread(args.source)
    if img is None:
        print(f"[ERROR] No se encontro la imagen: {args.source}")
        sys.exit(1)

    ui = CalibrationUI(img)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, ui.click)

    while True:
        cv2.imshow(WINDOW_NAME, ui.draw())
        key = cv2.waitKey(30) & 0xFF

        if key in (ord("i"), ord("I")):
            ui.show_instructions = not ui.show_instructions
        elif key in (ord("r"), ord("R")):
            ui.reset()
        elif key in (13, 10) and len(ui.points) == 4:
            break
        elif key in (27, ord("q"), ord("Q")):
            cv2.destroyAllWindows()
            print("[INFO] Calibracion cancelada.")
            return

    if len(ui.points) != 4:
        cv2.destroyAllWindows()
        print("[ERROR] Necesitas exactamente 4 puntos. Abortando.")
        sys.exit(1)

    measurements = read_measurements(ui)
    cv2.destroyAllWindows()
    if measurements is None:
        print("[INFO] Calibracion cancelada.")
        return

    ancho_real, largo_real = measurements
    pts_src = np.array(ui.points, dtype=np.float32)
    pts_dst = np.array([
        [0, 0],
        [ancho_real, 0],
        [ancho_real, largo_real],
        [0, largo_real]
    ], dtype=np.float32)

    # Cálculo matricial
    # method=0 corresponde al calculo directo DLT, sin RANSAC.
    H, _ = cv2.findHomography(pts_src, pts_dst, method=0)

    if H is not None:
        with open(PATH_CARPETA + args.output, "w") as f:
            json.dump(H.tolist(), f)
        print(f"\n[EXITO] Matriz de homografia guardada en {PATH_CARPETA}{args.output}")
        print("Mueve este archivo a la carpeta compartida de la Jetson.")
    else:
        print("\n[ERROR] Los puntos generan una geometría imposible. Repite el proceso.")


if __name__ == "__main__":
    main()