import numpy as np
TARGET_CLASSES = [
    # 🍽️ food & drink (kept as you wanted)
    39, 41, 42, 43, 44, 45,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,

    # 📱 ONLY important electronic
    67,  # cell phone

    # ⚾ interaction object
    32   # sports ball
]

CLASS_TO_IDX = {cls: i for i, cls in enumerate(TARGET_CLASSES)}
N = len(TARGET_CLASSES)

class YOLOExtractor:
    def __init__(self, yolo_model):
        self.yolo_model = yolo_model

    def extract_object(self, frame_yolo, hand_center):
        # ✅ MATCH NEW APPROACH
        results = self.yolo_model(frame_yolo, conf=0.25, verbose=False)[0]
        
        obj_presence = np.zeros(N)
        obj_distance = np.ones(N)  # default = far (1)
        
        obj_centers = {}
        
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                cls = int(box.cls.cpu().numpy())
                conf = float(box.conf.cpu().numpy())
                
                if cls not in CLASS_TO_IDX:
                    continue
                    
                if conf < 0.25:
                    continue
                    
                idx = CLASS_TO_IDX[cls]
                
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                
                obj_presence[idx] = 1
                
                if idx not in obj_centers:
                    obj_centers[idx] = []
                obj_centers[idx].append(center)
                
        h, w = frame_yolo.shape[:2]
        diag = np.sqrt(w*w + h*h)
        
        if hand_center is not None:
            for idx, centers in obj_centers.items():
                dists = [np.linalg.norm(hand_center - c) for c in centers]
                min_dist = min(dists)
                obj_distance[idx] = min_dist / diag
                
        obj_feat = np.concatenate([obj_presence, obj_distance])
        return obj_feat


class PoseExtractor:
    def __init__(self, pose_model):
        self.pose_model = pose_model
        
    def extract_pose(self, frame_yolo):
        pose_res = self.pose_model(frame_yolo, verbose=False)[0]
        
        if pose_res.keypoints is not None and len(pose_res.keypoints) > 0:
            kp = pose_res.keypoints.xy.cpu().numpy()[0]
            
            # Left wrist (9), Right wrist (10)
            if len(kp) >= 11:
                lw = kp[9]
                rw = kp[10]
                hand_center = (lw + rw) / 2.0
            else:
                hand_center = None
            
            # Normalize according to exact script rules
            kp = kp.copy()
            kp[:, 0] /= 960
            kp[:, 1] /= 720
            
            return kp.flatten(), hand_center
        else:
            kp = np.zeros((17, 2))
            return kp.flatten(), None
