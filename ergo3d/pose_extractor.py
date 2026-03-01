import mediapipe as mp
import numpy as np
import cv2

class PoseExtractor:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.JOINTS = {
            'nose':           0,
            'left_shoulder':  11, 'right_shoulder': 12,
            'left_elbow':     13, 'right_elbow':    14,
            'left_wrist':     15, 'right_wrist':    16,
            'left_hip':       23, 'right_hip':      24,
            'left_knee':      25, 'right_knee':     26,
            'left_ankle':     27, 'right_ankle':    28
        }

    def extract(self, frame_rgb):
        results = self.pose.process(frame_rgb)

        if not results.pose_world_landmarks:
            return None, None

        landmarks = results.pose_world_landmarks.landmark

        joints = {}
        for name, idx in self.JOINTS.items():
            lm = landmarks[idx]
            joints[name] = np.array([lm.x, lm.y, lm.z])

        confidences = {}
        for name, idx in self.JOINTS.items():
            confidences[name] = landmarks[idx].visibility

        return joints, confidences

    def is_reliable(self, confidences, joint_name, threshold=0.6):
        return confidences.get(joint_name, 0) >= threshold

    def draw_skeleton(self, frame, results):
        if results:
            self.mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS
            )
        return frame