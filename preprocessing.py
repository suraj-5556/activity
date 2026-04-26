import numpy as np
import cv2
from collections import Counter

# Target classes from the training notebook
TARGET_CLASSES = [
    39, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    63, 64, 65, 66, 67,
    73, 74, 75, 76, 77, 78, 79,
    24, 25, 26, 27, 28
]

def uniform_sample(frames, target_count=30):
    indices = np.linspace(0, len(frames) - 1, target_count).astype(int)
    return [frames[i] for i in indices]

def process_window(frames, yolo, pose_model):
    """
    Takes exactly 30 sampled frames from the buffer, outputs properly shaped seqs.
    """
    processed_rgb = []
    processed_pose = []
    processed_obj = []
    
    for frame in frames:
        # Resize for YOLO models input
        frame_yolo = cv2.resize(frame, (960, 720))
        
        # 1. Pose Feature Extraction
        kp, hand_center = pose_model.extract_pose(frame_yolo)
        
        # 2. Object Feature Extraction
        obj_feat = yolo.extract_object(frame_yolo, hand_center)
        
        # 3. RGB Processing exactly as in training script (NO BGR -> RGB)
        frame_small = cv2.resize(frame, (224, 224))
        frame_small = frame_small.astype(np.float32) / 255.0
        
        processed_rgb.append(frame_small)
        processed_pose.append(kp)
        processed_obj.append(obj_feat)
        
    # Build final object vector logic
    obj_seq = np.array(processed_obj)
    N = len(TARGET_CLASSES)
    
    # presence aggregation
    presence_avg = np.mean(obj_seq[:, :N], axis=0)

    # distance aggregation
    distance_avg = np.mean(obj_seq[:, N:], axis=0)

    final_obj_vector = np.concatenate([presence_avg, distance_avg])
        
    return np.array(processed_rgb), np.array(processed_pose), final_obj_vector
