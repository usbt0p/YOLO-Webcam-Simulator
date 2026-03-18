import cv2
import sys
import pyvirtualcam
from ultralytics import YOLO

def main(*text_prompts):
    """Runs YOLO detection and streams output to a v4l2loopback virtual camera."""
    model = YOLO("yoloe-26m-seg.pt")
    model.set_classes(text_prompts)

    width, height = 800, 600
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Initialize virtual camera on Linux (/dev/video10 or whichever v4l2loopback created)
    with pyvirtualcam.Camera(width=width, height=height, 
                             fps=fps, fmt=pyvirtualcam.PixelFormat.RGB) as cam:
        print(f"Virtual camera streaming to {cam.device}. Press Ctrl+C to quit.")

        while True:
            ret, frame = cap.read()
            if not ret: break

            results = model(frame, verbose=False, imgsz=width)
            result = results[0]

            for box in result.boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            
                colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
                color_rgb = colors[cls_id % len(colors)]
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color_rgb, 2)
                cv2.putText(frame, model.names[cls_id], (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_rgb, 2)

            # OpenCV uses BGR, but pyvirtualcam expects RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            cam.send(frame_rgb)
            cam.sleep_until_next_frame()

    cap.release()

#pyvirtualcam.PixelFormat.

if __name__ == "__main__":
    args = [str(i.replace("_", " ")) for i in sys.argv[1:]]
    main(*args)