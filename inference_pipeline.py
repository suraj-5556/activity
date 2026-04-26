import cv2
import time
import torch
import numpy as np
import gc
from collections import deque
from ultralytics import YOLO

from model_loader import load_local_model
from feature_extractors import YOLOExtractor, PoseExtractor
from preprocessing import process_window, uniform_sample

# Currently configured logic maps to an 8-class output based on the notebook structure
CLASS_MAP = {
    0: "ball_throw",
    1: "barbell_biceps_curl",
    2: "clapping",
    3: "drinking_water",
    4: "eating",
    5: "talking",
    6: "using_mobile",
    7: "waving_hand"
}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load PyTorch model
    model_path = "best_model.pth"
    try:
        model = load_local_model(model_path, device, num_classes=8)
        print("Successfully loaded Activity model.")
    except Exception as e:
        print(f"Error loading PyTorch model: {e}")
        return

    # 2. Load YOLO models
    try:
        yolo_base = YOLO("yolov10m.pt")
        pose_base = YOLO("yolov8n-pose.pt")
    except Exception as e:
        print(f"Error loading YOLO weights: {e}")
        return

    # Ensure memory is constrained for inference overhead. Model weights might auto-target device.
    yolo_base.to(device)
    pose_base.to(device)
    
    yolo_ext = YOLOExtractor(yolo_base)
    pose_ext = PoseExtractor(pose_base)

    # 3. Setup Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        return
        
    frame_buffer = deque(maxlen=60) # 60 frames
    
    last_pred_time = time.time()
    current_prediction = "Waiting for buffer..."
    current_confidence = 0.0
    iteration = 0
    
    # Overlay visual parameters
    font = cv2.FONT_HERSHEY_SIMPLEX
    start_time_str = "00:00"
    end_time_str = "00:02" # 60 frames is roughly 2 secs
    
    # Optional performance tracker
    frames_processed = 0
    start_fps_time = time.time()
    
    print("Beginning webcam stream... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame or stream ended.")
            break
            
        frame_buffer.append(frame)
        current_time = time.time()
        
        frames_processed += 1
        
        # Execute prediction when buffer is full (60 frames)
        if len(frame_buffer) == 60:
            # 1. Filter 60 frames to 30 frames
            sampled_frames = uniform_sample(list(frame_buffer), 30)
            
            # 2. Preprocess sequence wrapper
            rgb_seq, pose_seq, obj_vector = process_window(sampled_frames, yolo_ext, pose_ext)
            
            # 3. Convert to Tensors and format shapes: (1, 30, ...)
            rgb = torch.tensor(rgb_seq, dtype=torch.float32).unsqueeze(0).to(device)
            pose = torch.tensor(pose_seq, dtype=torch.float32).unsqueeze(0).to(device)
            obj = torch.tensor(obj_vector, dtype=torch.float32).unsqueeze(0).to(device)
            
            # 4. Predict
            with torch.no_grad():
                output = model(rgb, pose, obj)
                probs = torch.softmax(output, dim=1)
                conf, pred_idx = torch.max(probs, dim=1)
                
                pred_label = CLASS_MAP.get(pred_idx.item(), f"Unknown_{pred_idx.item()}")
                current_prediction = pred_label
                current_confidence = conf.item()
                
                # Print prediction
                print(f"Prediction: {current_prediction} | Confidence: {current_confidence*100:.1f}%")
                
            last_pred_time = current_time
            
            # Clear buffer to avoid accumulating lag
            frame_buffer.clear()
            
            # 5. Strict Memory Management
            del rgb, pose, obj, output, probs, conf, pred_idx
            
            iteration += 1
            if iteration % 5 == 0:
                torch.cuda.empty_cache()
            
            # Aggressive python garbage collection loop runs async usually, but this enforces bounds
            gc.collect()
            
            # Update display timestamp text overlay (faux window duration representation)
            elapsed_sys_time = int(current_time - start_fps_time)
            window_start = max(0, elapsed_sys_time - 1)
            start_time_str = f"{window_start//60:02d}:{window_start%60:02d}"
            end_time_str = f"{elapsed_sys_time//60:02d}:{elapsed_sys_time%60:02d}"
            
        # UI Application Logic
        display_frame = frame.copy()
        
        overlay_text = f"[{start_time_str} - {end_time_str}] -> {current_prediction} ({current_confidence*100:.1f}%)"
        cv2.rectangle(display_frame, (10, 10), (700, 50), (45, 45, 45), -1)
        cv2.putText(display_frame, overlay_text, (20, 40), font, 0.7, (200, 255, 100), 2, cv2.LINE_AA)
        
        cv2.imshow("Activity Streaming Pipeline", display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
