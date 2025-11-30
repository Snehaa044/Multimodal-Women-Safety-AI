# src/video/video_detector.py
# Uses ultralytics (YOLOv8) for object/action detection + simple heuristic for violence
from ultralytics import YOLO
import cv2
import numpy as np

# For prototype we use yolov8n (tiny) for speed; for production use custom-trained model on RWF
def load_yolo(weights='yolov8n.pt'):
    model = YOLO(weights)  # downloads if not present
    return model

def detect_violence_in_frame(yolo_model, frame):
    # Run detection; for demo we detect "person" + fast motion or aggressive pose heuristics
    results = yolo_model(frame)[0]
    # If many people clustered and fast motion -> possible altercation (prototype heuristic)
    # This is a heuristic fallback. Replace with an action classifier using RWF for production.
    persons = [r for r in results.boxes if r.cls == 0] if hasattr(results, 'boxes') else []
    # Using count as quick check
    if len(persons) >= 2:
        return True, results
    return False, results

def video_inference(video_path, out_path=None, show=False):
    model = load_yolo()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames_out = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        is_viol, results = detect_violence_in_frame(model, frame)
        if is_viol:
            cv2.putText(frame, "POSSIBLE VIOLENCE", (20,50), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        if show:
            cv2.imshow('out', frame)
            if cv2.waitKey(int(1000/fps)) & 0xFF == ord('q'):
                break
        if out_path:
            frames_out.append(frame)
    cap.release()
    if show:
        cv2.destroyAllWindows()
    if out_path and frames_out:
        h,w,_ = frames_out[0].shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w,h))
        for f in frames_out:
            writer.write(f)
        writer.release()
