"""Streamlit UI for live sing language recognition. Run from the project root: streamlit run app.py"""
import os

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import threading
import time
from pathlib import Path

import cv2
import streamlit as st

import config as C
from hand_tracking import HandTracker, draw_boxes, draw_landmarks, open_camera
from predict import load_bundle
from realtime import SignRecognizer

MODEL_PATH = Path(C.OUT_DIR) / "model" / "asl_model.keras"
OVERLAYS = ["None", "Hand boxes", "Landmarks", "Both"]
DISPLAY_SIZE = (960, 540)
THRESHOLD = 0.6


class Engine:
    """Owns camera, tracker and recognizer on a background thread; the UI only flips flags."""

    def __init__(self):
        self.camera_on = False
        self.overlay = "None"
        self.recognizing = False
        self.recognizer = None
        self.model_message = None
        self.error = None
        self.status, self.status_since = "Camera is off.", time.monotonic()
        self._lock = threading.Lock()
        self._frame_id, self._frame = 0, None
        self._label, self._score, self._fps = "", 0.0, 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _set_status(self, text):
        if text != self.status:
            self.status, self.status_since = text, time.monotonic()

    def toggle_camera(self):
        self.camera_on = not self.camera_on
        self.error = None
        if not self.camera_on:
            self.recognizing = False

    def toggle_recognition(self):
        self.recognizing = not self.recognizing and self.recognizer is not None

    def load_model(self, path):
        try:
            model, classes, cfg = load_bundle(path)
        except Exception as e:
            self.model_message = ("error", f"Could not load model from {path}: {e}")
            return
        self.recognizing = False
        self.recognizer = SignRecognizer(model, classes, cfg)
        words = ", ".join(c for c in classes if c != "_none")
        self.model_message = ("success", f"Model loaded from {path}. Words: {words}")

    def snapshot(self):
        with self._lock:
            return self._frame_id, self._frame, self._label, self._score, self._fps

    def _loop(self):
        cap = tracker = active = None
        last = time.monotonic()
        while True:
            try:
                if not self.camera_on:
                    if cap is not None:
                        cap.release()
                        cap = None
                    if tracker is not None:
                        tracker.close()
                        tracker = None
                    if self._frame is not None:
                        with self._lock:
                            self._frame, self._label, self._score = None, "", 0.0
                    self._set_status("Camera is off.")
                    time.sleep(0.05)
                    continue

                if cap is None:
                    self._set_status("Opening camera...")
                    cap = open_camera(C.CAMERA_INDEX)
                    if not cap.isOpened():
                        cap = None
                        self.error = "Cannot open the camera."
                        self.camera_on = False
                        continue
                    self._set_status("Waiting for the first frame...")

                ok, frame = cap.read()
                if not ok:
                    self.error = "The camera stopped delivering the frames."
                    self.camera_on = False
                    continue

                now = time.monotonic()
                recognizer = self.recognizer if self.recognizing else None
                if recognizer is not active:
                    if recognizer is not None:
                        recognizer.reset()
                    active = recognizer

                overlay = self.overlay
                label, score = "", 0.0
                if overlay != "None" or active is not None:
                    if tracker is None:
                        self._set_status("Starting hand tracking...")
                        tracker = HandTracker(fps=C.CAPTURE_FPS)
                    left, right, feat = tracker.process(frame, int(now * 1000))
                    if active is not None:
                        label, score = active.update(now, left, right, feat)
                    if overlay in ("Hand boxes", "Both"):
                        draw_boxes(frame, tracker)
                    if overlay in ("Landmarks", "Both"):
                        draw_landmarks(frame, tracker)
                elif tracker is not None:
                    tracker.close()
                    tracker = None

                view = cv2.cvtColor(cv2.flip(cv2.resize(frame, DISPLAY_SIZE), 1), cv2.COLOR_BGR2RGB)
                fps = 1.0 / max(now - last, 1e-3)
                last = now
                with self._lock:
                    self._frame_id += 1
                    self._frame, self._label, self._score, = view, label, score
                    self._fps = 0.9 * self._fps + 0.1 * fps
                self._set_status("Running.")
            except Exception as e:
                self.error = f"Processing error: {e}"
                self.camera_on = False
                self.recognizing = False


@st.cache_resource
def get_engine():
    return Engine()

st.set_page_config(page_title="Sign language recognition", layout="wide")
engine = get_engine()
st.title("Sign language recognition")

with st.sidebar:
    st.header("Model")
    st.caption(f"Path: {MODEL_PATH}")
    if st.button("Load model"):
        with st.spinner("Loading model..."):
            engine.load_model(MODEL_PATH)
    if engine.model_message:
        kind, text = engine.model_message
        (st.success if kind == "success" else st.error)(text)

    st.header("Camera")
    st.button("Turn camera off" if engine.camera_on else "Turn camera on",
              on_click=engine.toggle_camera)
    if engine.camera_on:
        st.session_state.setdefault("overlay", engine.overlay)
        engine.overlay = st.radio("Overlay", OVERLAYS, key="overlay")

    st.header("Recognition")
    can_recognize = engine.camera_on and engine.recognizer is not None
    st.button("Stop recognition" if engine.recognizing else "Start recognition",
              on_click=engine.toggle_recognition, disabled=not can_recognize,
              help=None if can_recognize else "Turn on the camera and load a model first.")


def show_video():
    if engine.error:
        st.error(engine.error)
    if not engine.camera_on:
        st.info("Camera is off.")
        return

    prediction, video, caption = st.empty(), st.empty(), st.empty()
    shown_id, shown_text = None, None
    while engine.camera_on:
        frame_id, frame, label, score, fps = engine.snapshot()

        text = None
        if engine.recognizing:
            text = f"### Sign: **{label}** ({score:.2f})" if label and score >= THRESHOLD else "..."
        if text != shown_text:
            if text:
                prediction.markdown(text)
            else:
                prediction.empty()
            shown_text = text

        if frame is None:
            video.info(f"{engine.status} ({time.monotonic() - engine.status_since:.0f} s)")
        elif frame_id != shown_id:
            video.image(frame, channels="RGB", output_format="JPEG")
            caption.caption(f"{fps:.1f} fps, frame {frame_id}")
            shown_id = frame_id
        time.sleep(0.03)
    st.rerun()

show_video()