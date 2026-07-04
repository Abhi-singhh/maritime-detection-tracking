import streamlit as st
import cv2
import tempfile
import time
from ultralytics import YOLO

st.set_page_config(page_title="Maritime Detection & Tracking", layout="wide")
st.title("🚢 Maritime Object Detection & Tracking")
st.write("Upload a video to detect and track vessels, buoys, and other maritime objects in real time.")

# Load model once (cached so it doesn't reload on every interaction)
@st.cache_resource
def load_model():
    return YOLO('runs/detect/runs/train/maritime_yolov8n_v1-4/weights/best.pt')

model = load_model()

uploaded_file = st.file_uploader("Upload a video", type=['mp4', 'avi', 'mov'])

if uploaded_file is not None:
    # Save uploaded file to a temp path so OpenCV can read it
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    st.video(uploaded_file)

    if st.button("Run Detection + Tracking"):
        model.predictor = None
        cap = cv2.VideoCapture(video_path)
        stframe = st.empty()
        stats = st.empty()

        frame_count = 0
        total_time = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            start = time.time()
            results = model.track(frame, persist=True, verbose=False)
            elapsed = time.time() - start
            total_time += elapsed
            frame_count += 1

            annotated_frame = results[0].plot()
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

            stframe.image(annotated_frame, channels="RGB")

            num_objects = len(results[0].boxes) if results[0].boxes is not None else 0
            current_fps = 1 / elapsed if elapsed > 0 else 0
            stats.markdown(f"**Frame {frame_count}** | Objects detected: {num_objects} | Inference speed: {current_fps:.1f} FPS")

        cap.release()
        st.success(f"Done — processed {frame_count} frames, avg {frame_count/total_time:.1f} FPS")