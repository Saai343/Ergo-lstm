import cv2
import numpy as np

class Visualizer:

    def __init__(self):
        self.FONT       = cv2.FONT_HERSHEY_SIMPLEX
        self.FONT_SCALE = 0.55
        self.THICKNESS  = 2

    def get_risk_color(self, risk_level):
        colors = {
            "Negligible": (0, 255, 0),
            "Acceptable": (0, 255, 0),
            "Low":        (0, 255, 0),
            "Medium":     (0, 165, 255),
            "High":       (0, 0, 255),
            "Very High":  (0, 0, 139),
        }
        return colors.get(risk_level, (255, 255, 255))

    def draw_hud(self, frame, angles, reba, rula, temporal):
        h, w  = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (320, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        color = self.get_risk_color(reba['risk_level'])
        y     = 25
        gap   = 22

        cv2.putText(frame, "ERGONOMIC MONITOR",
                    (10, y), self.FONT, 0.6, (255, 255, 255), 2)
        y += gap + 5

        cv2.line(frame, (10, y), (310, y), (100, 100, 100), 1)
        y += 15

        cv2.putText(frame, f"REBA Score : {reba['final_score']}",
                    (10, y), self.FONT, self.FONT_SCALE, color, self.THICKNESS)
        y += gap

        cv2.putText(frame, f"RULA Score : {rula['final_score']}",
                    (10, y), self.FONT, self.FONT_SCALE, color, self.THICKNESS)
        y += gap

        cv2.putText(frame, f"Risk       : {reba['risk_level']}",
                    (10, y), self.FONT, self.FONT_SCALE, color, self.THICKNESS)
        y += gap + 5

        cv2.line(frame, (10, y), (310, y), (100, 100, 100), 1)
        y += 15

        cv2.putText(frame, f"Trunk      : {angles['trunk_flexion']}",
                    (10, y), self.FONT, self.FONT_SCALE, (200, 200, 200), 1)
        y += gap
        cv2.putText(frame, f"Neck       : {angles['neck_flexion']}",
                    (10, y), self.FONT, self.FONT_SCALE, (200, 200, 200), 1)
        y += gap
        cv2.putText(frame, f"R Arm      : {angles['right_arm_elevation']}",
                    (10, y), self.FONT, self.FONT_SCALE, (200, 200, 200), 1)
        y += gap
        cv2.putText(frame, f"L Arm      : {angles['left_arm_elevation']}",
                    (10, y), self.FONT, self.FONT_SCALE, (200, 200, 200), 1)
        y += gap + 5

        cv2.line(frame, (10, y), (310, y), (100, 100, 100), 1)
        y += 15

        cv2.putText(frame, f"Hold Time  : {temporal['hold_duration']}s",
                    (10, y), self.FONT, self.FONT_SCALE, (200, 200, 200), 1)
        y += gap
        cv2.putText(frame, f"Reps/min   : {temporal['rep_rate_per_min']}",
                    (10, y), self.FONT, self.FONT_SCALE, (200, 200, 200), 1)
        y += gap

        # LSTM output
        lstm_color = self.get_risk_color(temporal['lstm_risk'])
        cv2.putText(frame, f"LSTM Risk  : {temporal['lstm_risk']}",
                    (10, y), self.FONT, self.FONT_SCALE, (255, 255, 0), 1)
        y += gap
        cv2.putText(frame, f"LSTM Conf  : {temporal['lstm_confidence']}%",
                    (10, y), self.FONT, self.FONT_SCALE, (255, 255, 0), 1)
        y += gap

        if temporal['static_penalty'] > 0:
            cv2.putText(frame, "! STATIC HOLD PENALTY",
                        (10, y), self.FONT, 0.5, (0, 0, 255), 2)
            y += gap

        self.draw_risk_bar(frame, reba['final_score'], y + 10)
        return frame

    def draw_risk_bar(self, frame, score, y_pos):
        bar_x     = 10
        bar_w     = 300
        bar_h     = 18
        max_score = 15

        cv2.rectangle(frame, (bar_x, y_pos),
                      (bar_x + bar_w, y_pos + bar_h), (50, 50, 50), -1)

        fill = min(int((score / max_score) * bar_w), bar_w)

        if score <= 3:
            bar_color = (0, 255, 0)
        elif score <= 7:
            bar_color = (0, 165, 255)
        else:
            bar_color = (0, 0, 255)

        cv2.rectangle(frame, (bar_x, y_pos),
                      (bar_x + fill, y_pos + bar_h), bar_color, -1)
        cv2.rectangle(frame, (bar_x, y_pos),
                      (bar_x + bar_w, y_pos + bar_h), (255, 255, 255), 1)
        cv2.putText(frame, f"Risk Bar: {score}/15",
                    (bar_x, y_pos + bar_h + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return frame

    def draw_posture_label(self, frame, label, color):
        h, w      = frame.shape[:2]
        text_size = cv2.getTextSize(label, self.FONT, 0.7, 2)[0]
        x = w - text_size[0] - 10
        y = 30
        cv2.putText(frame, label, (x, y), self.FONT, 0.7, color, 2)
        return frame