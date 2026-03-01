import cv2
import mediapipe as mp
import os

from pose_extractor   import PoseExtractor
from angle_calculator import AngleCalculator
from reba_scorer      import REBAScorer
from rula_scorer      import RULAScorer
from temporal_model   import TemporalModel
from visualizer       import Visualizer
from report_generator import ReportGenerator

# ─────────────────────────────────────
# STARTUP MENU
# ─────────────────────────────────────
print("\n" + "="*45)
print("       ERGONOMIC MONITORING SYSTEM")
print("="*45)
print("  1. Open Camera (Live)")
print("  2. Upload Video (From Folder)")
print("="*45)

choice = input("Enter choice (1 or 2): ").strip()

if choice == '1':
    VIDEO_SOURCE = 0
    print("Starting camera...\n")

elif choice == '2':
    print("\nEnter full path to your video file.")
    print("Example: D:\\Videos\\worker.mp4")
    path = input("Video path: ").strip().strip('"')
    if not os.path.exists(path):
        print(f"\nERROR: File not found → {path}")
        exit()
    VIDEO_SOURCE = path
    print(f"\nVideo loaded: {path}\n")

else:
    print("Invalid choice. Exiting.")
    exit()

# ─────────────────────────────────────
# LOAD LSTM WEIGHTS IF AVAILABLE
# ─────────────────────────────────────
lstm_weights = 'outputs/lstm_weights.pth'
lstm_path    = lstm_weights if os.path.exists(lstm_weights) else None

# ─────────────────────────────────────
# INIT ALL MODULES
# ─────────────────────────────────────
extractor  = PoseExtractor()
calculator = AngleCalculator()
reba       = REBAScorer()
rula       = RULAScorer()
temporal   = TemporalModel(fps=30, model_path=lstm_path)
visualizer = Visualizer()
reporter   = ReportGenerator(output_dir='outputs')

mp_pose_raw = mp.solutions.pose
pose_raw    = mp_pose_raw.Pose(model_complexity=2)

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    raise ValueError(f"Cannot open video source: {VIDEO_SOURCE}")

# ─────────────────────────────────────
# OUTPUT VIDEO WRITER
# ─────────────────────────────────────
fps    = cap.get(cv2.CAP_PROP_FPS) or 30
w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
os.makedirs('outputs/annotated_videos', exist_ok=True)

writer = cv2.VideoWriter(
    'outputs/annotated_videos/output.avi',
    cv2.VideoWriter_fourcc(*'XVID'),
    fps, (w, h)
)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if total_frames > 0:
    print(f"Total frames to process: {total_frames}\n")

print("System started. Press Q to quit.\n")

frame_num = 0
LOG_EVERY_N = 5

# ─────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    joints, confidences = extractor.extract(frame_rgb)

    if joints is not None:

        angles      = calculator.compute_all(joints)

        reba_result = reba.compute(angles, joints)

        temp_result = temporal.update(
            angles,
            reba_score=reba_result['final_score']
        )

        reba_result = reba.compute(
            angles, joints,
            activity_score=temp_result['total_penalty']
        )

        rula_result = rula.compute(
            angles, joints,
            muscle_use=temp_result['static_penalty'],
            force_load=0
        )

        raw_results = pose_raw.process(frame_rgb)
        if raw_results.pose_landmarks:
            color = reba_result['risk_color']
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                raw_results.pose_landmarks,
                mp_pose_raw.POSE_CONNECTIONS,
                mp.solutions.drawing_utils.DrawingSpec(
                    color=color, thickness=2, circle_radius=3),
                mp.solutions.drawing_utils.DrawingSpec(
                    color=color, thickness=2)
            )

        frame = visualizer.draw_hud(
            frame, angles, reba_result, rula_result, temp_result)

        frame = visualizer.draw_posture_label(
            frame,
            temp_result['posture_label'].split('|')[0],
            reba_result['risk_color']
        )

        if frame_num % 30 == 0:
            print(
                f"Frame {frame_num:>5} | "
                f"REBA: {reba_result['final_score']} | "
                f"RULA: {rula_result['final_score']} | "
                f"Risk: {reba_result['risk_level']:<10} | "
                f"LSTM: {temp_result['lstm_risk']:<12} | "
                f"Hold: {temp_result['hold_duration']}s"
            )

        if frame_num % LOG_EVERY_N == 0:
            reporter.log_frame(
                frame_num, angles,
                reba_result, rula_result, temp_result)

        reporter.save_frame(frame, frame_num, reba_result['risk_level'])

    else:
        if frame_num % 60 == 0:
            print(f"Frame {frame_num:>5} | No pose detected")

    writer.write(frame)

    cv2.imshow('Ergonomic Monitor', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\nUser quit early.")
        break

    frame_num += 1

# ─────────────────────────────────────
# CLEANUP + TRAIN LSTM
# ─────────────────────────────────────
cap.release()
writer.release()
cv2.destroyAllWindows()

temporal.train_online(epochs=5)
reporter.print_summary()

print(f"\nAnnotated video → outputs/annotated_videos/output.avi")
print("Done. Check outputs/ folder for all results.")
