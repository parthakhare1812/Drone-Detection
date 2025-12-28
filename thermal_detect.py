import torch
import cv2
import time

# 1. Load Custom-Trained YOLOv5 Model
# Fine-tuned on BIRDSAI dataset (labels: 0=Animal, 1=Human, 2=Vehicle)
model = torch.hub.load('ultralytics/yolov5', 'custom', path='models/thermal_poacher_v1.pt')

def process_drone_feed(video_source):
    cap = cv2.VideoCapture(video_source)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # 2. Inference
        # Thermal images are often single-channel; YOLOv5 handles 3-channel conversion internally
        results = model(frame)
        
        # 3. Filter for Threats
        detections = results.xyxy[0].cpu().numpy()
        for x1, y1, x2, y2, conf, cls in detections:
            label = model.names[int(cls)]
            
            if label in ['human', 'vehicle'] and conf > 0.5:
                trigger_poacher_alert(label, conf, (x1, y1))
                
        # Optional: Display for Ground Control Station (GCS)
        cv2.imshow('Thermal Surveillance', results.render()[0])
        if cv2.waitKey(1) == ord('q'): break

    cap.release()

def trigger_poacher_alert(target, confidence, coords):
    # Simulated LoRa or Satellite alert
    print(f"!!! POACHER ALERT: {target.upper()} detected at {coords} (Conf: {confidence:.2f})")
    # In production, send GPS coordinates from drone telemetry here

if __name__ == "__main__":
    process_drone_feed(0) # Use 0 for live webcam or 'video.mp4'