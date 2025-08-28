import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
mp_pose = mp.solutions.pose

class MPWrappers:
    def __init__(self, hands=True, face=True, pose=True):
        self.hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.4, min_tracking_confidence=0.4) if hands else None
        self.face = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.4) if face else None
        self.pose = mp_pose.Pose(static_image_mode=False, model_complexity=0, enable_segmentation=False, min_detection_confidence=0.35, min_tracking_confidence=0.35) if pose else None

    def process(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        hand_bboxes = []
        if self.hands:
            hand_res = self.hands.process(frame_rgb)
            if hand_res.multi_hand_landmarks:
                for lm in hand_res.multi_hand_landmarks:
                    xs = [int(p.x * w) for p in lm.landmark]
                    ys = [int(p.y * h) for p in lm.landmark]
                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                    hand_bboxes.append((np.array([x1, y1, x2, y2], dtype=float), 0.9))
        face_bboxes = []
        if self.face:
            face_res = self.face.process(frame_rgb)
            if face_res.detections:
                for d in face_res.detections:
                    bb = d.location_data.relative_bounding_box
                    x1 = int(bb.xmin * w); y1 = int(bb.ymin * h)
                    x2 = int((bb.xmin + bb.width) * w); y2 = int((bb.ymin + bb.height) * h)
                    face_bboxes.append((np.array([x1, y1, x2, y2], dtype=float), float(d.score[0])))
        pose_landmarks = None
        if self.pose:
            pose_res = self.pose.process(frame_rgb)
            if pose_res.pose_landmarks:
                pose_landmarks = [(int(p.x * w), int(p.y * h)) for p in pose_res.pose_landmarks.landmark]
        return hand_bboxes, face_bboxes, pose_landmarks

    @staticmethod
    def hips_knees_rect(pose_landmarks):
        # Returns a rectangle (x1,y1,x2,y2) roughly spanning hips to knees
        if pose_landmarks is None:
            return None
        # Landmarks indices: https://google.github.io/mediapipe/solutions/pose.html
        # 23/24 = left/right hip, 25/26 = left/right knee
        try:
            pts = [pose_landmarks[23], pose_landmarks[24], pose_landmarks[25], pose_landmarks[26]]
        except Exception:
            return None
        xs = [p[0] for p in pts if p is not None]
        ys = [p[1] for p in pts if p is not None]
        if not xs or not ys:
            return None
        pad = 10
        return (float(max(min(xs)-pad,0)), float(max(min(ys)-pad,0)), float(min(max(xs)+pad,1e9)), float(min(max(ys)+pad,1e9)))
