import time
import numpy as np
import torch
import torch.nn as nn
from collections import deque


class PostureLSTM(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, num_layers=2, num_classes=4):
        super(PostureLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        out, _ = self.lstm(x, (h0, c0))
        out = self.classifier(out[:, -1, :])
        return out


class TemporalModel:

    SEQUENCE_LENGTH = 60
    INPUT_FEATURES  = 8
    CLASSES         = ['Negligible', 'Low', 'Medium', 'High']

    def __init__(self, fps=30, model_path=None):
        self.fps = fps

        self.angle_buffer    = deque(maxlen=self.SEQUENCE_LENGTH)
        self.current_posture = None
        self.posture_start   = None
        self.hold_duration   = 0.0
        self.static_threshold = 30.0

        self.trunk_history   = deque(maxlen=300)
        self.time_history    = deque(maxlen=300)
        self.rep_threshold   = 4

        self.device = torch.device('cpu')
        self.model  = PostureLSTM(
            input_size  = self.INPUT_FEATURES,
            hidden_size = 64,
            num_layers  = 2,
            num_classes = len(self.CLASSES)
        ).to(self.device)

        self.lstm_ready   = False
        self.training_data = []

        if model_path:
            try:
                self.model.load_state_dict(
                    torch.load(model_path, map_location=self.device))
                self.model.eval()
                self.lstm_ready = True
                print("LSTM model loaded successfully.")
            except Exception as e:
                print(f"LSTM weights not found — starting fresh: {e}")
        else:
            self.model.eval()
            print("LSTM initialized — will train on session data.")

    def angles_to_vector(self, angles):
        return np.array([
            angles['trunk_flexion'],
            angles['trunk_lateral_bend'],
            angles['trunk_rotation'],
            angles['neck_flexion'],
            angles['right_arm_elevation'],
            angles['left_arm_elevation'],
            angles['right_elbow_angle'],
            angles['left_elbow_angle'],
        ], dtype=np.float32)

    def normalize_vector(self, vec):
        max_angles = np.array([90, 45, 45, 60, 180, 180, 180, 180], dtype=np.float32)
        return np.clip(vec / max_angles, 0, 1)

    def posture_label_str(self, angles):
        trunk = angles['trunk_flexion']
        neck  = angles['neck_flexion']
        r_arm = angles['right_arm_elevation']

        if trunk > 60:
            t = "severe_bend"
        elif trunk > 20:
            t = "moderate_bend"
        else:
            t = "neutral"

        n = "neck_forward" if neck > 20 else "neck_neutral"
        a = "overhead" if r_arm > 90 else ("elevated" if r_arm > 45 else "low")
        return f"{t}|{n}|{a}"

    def lstm_predict(self):
        if len(self.angle_buffer) < self.SEQUENCE_LENGTH:
            return None, None

        sequence = np.array(self.angle_buffer)
        sequence = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(sequence)
            probs  = torch.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)

        return pred.item(), conf.item()

    def reba_to_label(self, reba_score):
        if reba_score <= 2:
            return 0
        elif reba_score <= 4:
            return 1
        elif reba_score <= 7:
            return 2
        else:
            return 3

    def collect_training_sample(self, reba_score):
        if len(self.angle_buffer) == self.SEQUENCE_LENGTH:
            sequence = np.array(self.angle_buffer)
            label    = self.reba_to_label(reba_score)
            self.training_data.append((sequence.copy(), label))

    def train_online(self, epochs=5):
        if len(self.training_data) < 20:
            print("Not enough data to train LSTM yet.")
            return

        print(f"\nTraining LSTM on {len(self.training_data)} samples...")
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            total_loss = 0
            for seq, label in self.training_data:
                x = torch.FloatTensor(seq).unsqueeze(0)
                y = torch.LongTensor([label])
                optimizer.zero_grad()
                out  = self.model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg = total_loss / len(self.training_data)
            print(f"  Epoch {epoch+1}/{epochs} — Loss: {avg:.4f}")

        self.model.eval()
        import os
        os.makedirs('outputs', exist_ok=True)
        torch.save(self.model.state_dict(), 'outputs/lstm_weights.pth')
        print("LSTM weights saved → outputs/lstm_weights.pth\n")

    def estimate_repetition_rate(self):
        if len(self.trunk_history) < 60:
            return 0.0
        angles   = np.array(self.trunk_history)
        signal   = angles - np.mean(angles)
        crossings = np.where(np.diff(np.sign(signal)))[0]
        num_reps  = len(crossings) / 2
        if len(self.time_history) >= 2:
            window = self.time_history[-1] - self.time_history[0]
            if window > 0:
                return (num_reps / window) * 60
        return 0.0

    def update(self, angles, reba_score=None):
        now = time.time()

        vec = self.angles_to_vector(angles)
        vec = self.normalize_vector(vec)
        self.angle_buffer.append(vec)

        self.trunk_history.append(angles['trunk_flexion'])
        self.time_history.append(now)

        label_str = self.posture_label_str(angles)
        if self.current_posture != label_str:
            self.current_posture = label_str
            self.posture_start   = now
            self.hold_duration   = 0.0
        else:
            self.hold_duration = now - self.posture_start

        static_penalty = 1 if self.hold_duration >= self.static_threshold else 0
        rep_rate       = self.estimate_repetition_rate()
        rep_penalty    = 1 if rep_rate >= self.rep_threshold else 0

        lstm_class, lstm_conf = self.lstm_predict()
        lstm_risk = self.CLASSES[lstm_class] if lstm_class is not None else "Buffering..."

        if reba_score is not None:
            self.collect_training_sample(reba_score)

        return {
            'posture_label':    label_str,
            'hold_duration':    round(self.hold_duration, 1),
            'static_penalty':   static_penalty,
            'rep_rate_per_min': round(rep_rate, 1),
            'rep_penalty':      rep_penalty,
            'total_penalty':    static_penalty + rep_penalty,
            'lstm_risk':        lstm_risk,
            'lstm_confidence':  round(lstm_conf * 100, 1) if lstm_conf else 0.0
        }

    def reset(self):
        self.angle_buffer.clear()
        self.trunk_history.clear()
        self.time_history.clear()
        self.current_posture = None
        self.posture_start   = None
        self.hold_duration   = 0.0