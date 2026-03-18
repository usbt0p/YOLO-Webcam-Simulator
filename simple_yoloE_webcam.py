import cv2
import numpy as np
from ultralytics import YOLO


def main(*text_prompts):
    # Load standard yoloe and provide text for its detections
    model = YOLO("yoloe-26m-seg.pt")

    model.set_classes(text_prompts)

    # Open webcam (0) or video file
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800) # 1280, 864, 800
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600) # 720, 480, 600

    print("Starting... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        results = model(frame, verbose=False, imgsz=800)
        result = results[0]

        for box in result.boxes:
            cls_id = int(box.cls[0])
            
            x1, y1, x2, y2 = box.xyxy[0].tolist()
        
            # cycle colours based on class index
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
            color_rgb = colors[cls_id % len(colors)]
            
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color_rgb, 2)
            cv2.putText(frame, model.names[cls_id], (int(x1), int(y1)-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_rgb, 2)

        cv2.imshow('YOLOE26 Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import sys
    '''especificar clases con: python3 prueba_yoloE26.py bottle cup, separacion con _ si tiene espacio (por ejemplo: happy_face sad_face)'''
    args = [str(i.replace("_", " ")) for i in sys.argv[1:]]
    main(*args)