import csv
import os
import cv2
from datetime import datetime

class ReportGenerator:

    def __init__(self, output_dir='outputs'):
        self.output_dir  = output_dir
        self.csv_dir     = os.path.join(output_dir, 'csv_reports')
        self.frames_dir  = os.path.join(output_dir, 'frames')
        self.video_dir   = os.path.join(output_dir, 'annotated_videos')

        os.makedirs(self.csv_dir,    exist_ok=True)
        os.makedirs(self.frames_dir, exist_ok=True)
        os.makedirs(self.video_dir,  exist_ok=True)

        self.rows       = []
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_path   = os.path.join(
                            self.csv_dir,
                            f'report_{self.session_id}.csv')

        self.headers = [
            'frame', 'timestamp',
            'trunk_flexion', 'trunk_lateral_bend', 'trunk_rotation',
            'neck_flexion',
            'right_arm_elevation', 'left_arm_elevation',
            'right_elbow_angle', 'left_elbow_angle',
            'reba_neck', 'reba_trunk', 'reba_legs',
            'reba_score_a', 'reba_upper_arm', 'reba_score_b',
            'reba_final', 'reba_risk',
            'rula_final', 'rula_risk',
            'hold_duration', 'rep_rate', 'static_penalty',
            'lstm_risk', 'lstm_confidence',
            'total_activity_penalty'
        ]

        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(self.headers)

        print(f"Report will be saved to: {self.csv_path}")

    def log_frame(self, frame_num, angles, reba, rula, temporal):
        row = [
            frame_num,
            datetime.now().strftime('%H:%M:%S.%f')[:-3],
            angles['trunk_flexion'],
            angles['trunk_lateral_bend'],
            angles['trunk_rotation'],
            angles['neck_flexion'],
            angles['right_arm_elevation'],
            angles['left_arm_elevation'],
            angles['right_elbow_angle'],
            angles['left_elbow_angle'],
            reba['neck_score'],
            reba['trunk_score'],
            reba['legs_score'],
            reba['score_a'],
            reba['upper_arm'],
            reba['score_b'],
            reba['final_score'],
            reba['risk_level'],
            rula['final_score'],
            rula['risk_level'],
            temporal['hold_duration'],
            temporal['rep_rate_per_min'],
            temporal['static_penalty'],
            temporal['lstm_risk'],
            temporal['lstm_confidence'],
            temporal['total_penalty']
        ]

        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

        self.rows.append(row)

    def save_frame(self, frame, frame_num, risk_level):
        if risk_level in ['High', 'Very High']:
            path = os.path.join(
                self.frames_dir,
                f'frame_{frame_num}_{risk_level}.jpg')
            cv2.imwrite(path, frame)

    def print_summary(self):
        if not self.rows:
            print("No data recorded.")
            return

        reba_scores = [r[16] for r in self.rows]
        rula_scores = [r[18] for r in self.rows]

        print("\n" + "="*45)
        print("         SESSION SUMMARY")
        print("="*45)
        print(f"Total frames analyzed : {len(self.rows)}")
        print(f"REBA — Max: {max(reba_scores)}  "
              f"Avg: {sum(reba_scores)/len(reba_scores):.1f}  "
              f"Min: {min(reba_scores)}")
        print(f"RULA — Max: {max(rula_scores)}  "
              f"Avg: {sum(rula_scores)/len(rula_scores):.1f}  "
              f"Min: {min(rula_scores)}")
        print(f"Report saved to      : {self.csv_path}")
        print("="*45)