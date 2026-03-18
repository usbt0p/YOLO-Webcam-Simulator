"""Interfaz de cámara virtual con detección y segmentación de YOLO.
'Intercepta' la webcam a través de v4l2loopback usando pyvirtualcam y
aplica detección y segmentación de YOLO en tiempo real, con prompts de texto.
Esto te permite usar la salida procesada como una cámara virtual en otras aplicaciones (Zoom, Teams, Discord...).

Permite cambiar las clases detectadas en tiempo real escribiendo en la terminal.
Ejemplo de uso:
    python mock_webcam_good.py person glasses clothes
    Luego, en la terminal, puedes escribir nuevas clases para detectar:
    > cat dog
    Esto actualizará las clases detectadas a gato y perro (si el modelo las soporta).

Requisitos: necesitas tener instalado v4l2loopback y pyvirtualcam, 
    además de OpenCV y Ultralytics YOLO. Una GPU es recomendable también.
"""

import cv2
import sys
import numpy as np
import pyvirtualcam
import threading
from ultralytics import YOLO

# Variable para comunicar clases del hilo de texto al hilo de vídeo
nuevas_clases = None


def input_thread():
    """Lee nuevas clases de la terminal de fondo."""
    global nuevas_clases
    while True:
        new_input = input().strip()
        if new_input:
            nuevas_clases = [c.replace("_", " ") for c in new_input.split()]


def draw_masks(frame, result, colors):
    """Dibuja las máscaras de segmentación de YOLO con semitransparencia."""
    if result.masks is None:
        return frame

    overlay = frame.copy()

    # masks.xy contiene las coordenadas de los polígonos
    for i, segment in enumerate(result.masks.xy):
        cls_id = int(result.boxes.cls[i])

        # Prevenir errores si la clase acaba de cambiar
        if cls_id >= len(result.names):
            continue

        color_rgb = colors[cls_id % len(colors)]
        pts = np.int32([segment])
        cv2.fillPoly(overlay, pts, color_rgb)

    # Mezclar la capa de polígonos con el frame original (0.4 de opacidad)
    return cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)


def main(*text_prompts):
    """Ejecuta YOLO y transmite a cámara virtual."""
    global nuevas_clases
    model = YOLO("yoloe-26m-seg.pt") # TODO opción para elegir modelo y cargar pesos personalizados

    if text_prompts:
        model.set_classes(text_prompts)

    threading.Thread(target=input_thread, daemon=True).start()

    width, height = 960, 720  # 800, 600 #1280, 720
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    with pyvirtualcam.Camera(
        width=width, height=height, fps=fps, fmt=pyvirtualcam.PixelFormat.RGB
    ) as cam:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Cambiar clases de forma segura en el hilo principal
            if nuevas_clases:
                # Fix para un bug de Ultralytics (reconvertir tupla a dict)
                if isinstance(model.model.names, tuple):
                    model.model.names = dict(enumerate(model.model.names))

                model.set_classes(nuevas_clases)
                print(f"\n[+] Clases actualizadas a: {nuevas_clases}")
                nuevas_clases = None

            results = model(frame, verbose=False, imgsz=width)
            result = results[0]

            colors = [
                (255, 0, 0),
                (0, 255, 0),
                (0, 0, 255),
                (255, 255, 0),
                (255, 0, 255),
                (0, 255, 255),
            ]

            frame = draw_masks(frame, result, colors)

            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id >= len(model.names):
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                color_rgb = colors[cls_id % len(colors)]

                cv2.rectangle(frame, (x1, y1), (x2, y2), color_rgb, 2)
                cv2.putText(
                    frame,
                    model.names[cls_id],
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color_rgb,
                    2,
                )

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cam.send(frame_rgb)
            cam.sleep_until_next_frame()

    cap.release()


if __name__ == "__main__":
    # some useful commands to test
    # ffplay /dev/video2 # para ver la cámara virtual en Linux
    # ls -l /dev/video* # para ver los dispositivos de vídeo disponibles, uno de ellos será la cámara virtual

    # TODO get and set default values for camera ssettings (contrast, brightess) (~/.config/guvcview)
    # TODO add option to add (+) remove (-) or reset (*) detections
    # TODO add unique colors for each class (store in dict) instead of cycling through a list
    # TODO add option to toggle masks on/off and same for detections
    # TODO add option to save current frame
    # TODO figure out why yoloe26 does not correctly detect some classes (head, face, hand...).
    # Not in the training data? Or a bug in the code / postprocesing (bad nms, threshold...)?

    args = [str(i.replace("_", " ")) for i in sys.argv[1:]]
    main(*args)
