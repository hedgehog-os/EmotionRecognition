# app_qt.py
"""
Modern PyQt5 application for real-time Emotion Recognition.
Features:
 - Camera selection
 - Camera settings (resolution)
 - Load model (.pth checkpoint containing model state_dict; model architecture inferred via timm name)
 - Start/Stop recognition
 - Toggle display of FPS, confidence, face box
 - Optional face detection (Haar cascade) to crop to face before inference
 - Temporal smoothing of predictions
 - Panel with additional info (history, model path, stats)
Notes:
 - Model should be a state_dict compatible with timm.create_model(model_name, num_classes=..., pretrained=False)
 - If your checkpoint contains meta info like 'img_size' or 'backbone', the UI will try to read them.
"""
import sys
import os
import time
from collections import deque
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
import timm

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QComboBox,
    QFileDialog, QCheckBox, QSpinBox, QTextEdit, QGroupBox, QGridLayout, QMessageBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont

# ----------------------------
# Utility: enumerate available cameras
# ----------------------------
def list_cameras(max_devices=6):
    cams = []
    for i in range(max_devices):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
        if cap is None or not cap.isOpened():
            if cap:
                cap.release()
            continue
        ret, _ = cap.read()
        if ret:
            cams.append(i)
        cap.release()
    return cams

# ----------------------------
# Worker thread: capture + inference
# ----------------------------
class InferenceWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray)           # BGR frame to display
    stats_ready = pyqtSignal(dict)                 # fps, confidence, label
    model_loaded = pyqtSignal(dict)                # metadata
    error = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._run = False
        self.cap_index = 0
        self.width = 640
        self.height = 480
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = None
        self.classes = ['angry','disgust','fear','happy','neutral','sad','surprise']
        self.img_size = 112
        self.use_face = True
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.show_fps = True
        self.show_conf = True
        self.smoothing = True
        self.smooth_queue = deque(maxlen=5)  # moving average over last N prob vectors

    def configure_camera(self, index:int, width:int, height:int):
        self.cap_index = int(index)
        self.width = int(width)
        self.height = int(height)

    def load_model(self, model_path:str, backbone_name:str=None, num_classes:int=7, img_size:int=112):
        """
        Attempt to load model checkpoint.
        If backbone_name provided, use that; otherwise try to read 'backbone' in checkpoint.
        Returns metadata dict via model_loaded signal.
        """
        try:
            ckpt = torch.load(model_path, map_location=self.device)
        except Exception as e:
            self.error.emit(f"Failed to load checkpoint: {e}")
            return

        # detect backbone and img_size from checkpoint if present
        backbone = backbone_name or ckpt.get("backbone", None) or "tf_efficientnetv2_b0"
        img_size_ckpt = ckpt.get("img_size", None) or img_size

        # create model skeleton using timm
        try:
            model = timm.create_model(backbone, pretrained=False, num_classes=num_classes)
        except Exception as e:
            # fallback to a common model
            try:
                model = timm.create_model("tf_efficientnetv2_b0", pretrained=False, num_classes=num_classes)
                backbone = "tf_efficientnetv2_b0"
            except Exception as e2:
                self.error.emit(f"Failed to create model: {e2}")
                return

        # load state_dict
        state_dict = ckpt if isinstance(ckpt, dict) and "state_dict" not in ckpt and "model_state_dict" not in ckpt else None
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif isinstance(ckpt, dict) and all(k.startswith('module.') or k.startswith('backbone') or k.startswith('_') or True for k in ckpt.keys()):
            # try treat ckpt itself as state_dict
            state_dict = ckpt

        if state_dict is None:
            self.error.emit("Checkpoint format not recognized (no state_dict found).")
            return

        # fix keys if saved from DataParallel
        new_sd = {}
        for k,v in state_dict.items():
            new_key = k.replace("module.", "") if k.startswith("module.") else k
            # allow possible prefixes like model_state_dict...
            new_sd[new_key] = v
        try:
            model.load_state_dict(new_sd, strict=False)
        except Exception as e:
            # try more relaxed: some heads may differ; still load partial
            try:
                model.load_state_dict(new_sd, strict=False)
            except Exception as e2:
                self.error.emit(f"Failed to load state_dict into model: {e2}")
                return

        model.to(self.device)
        model.eval()
        self.model = model
        self.img_size = int(img_size_ckpt)

        # build transform
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485]*3, [0.229]*3)
        ])
        meta = {"backbone": backbone, "img_size": self.img_size, "num_classes": num_classes, "model_path": model_path}
        self.model_loaded.emit(meta)

    def run(self):
        # open camera
        cap = cv2.VideoCapture(self.cap_index, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
        if not cap.isOpened():
            self.error.emit(f"Cannot open camera {self.cap_index}")
            return
        # set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self._run = True
        prev = time.time()
        while self._run:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            # optionally find largest face and crop
            face_box = None
            face_img_for_model = None
            if self.use_face:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
                if len(faces) > 0:
                    # choose largest face
                    faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
                    x,y,w,h = faces[0]
                    # expand box a bit
                    pad = int(0.2 * max(w,h))
                    x1 = max(0, x-pad); y1 = max(0, y-pad)
                    x2 = min(frame.shape[1], x + w + pad); y2 = min(frame.shape[0], y + h + pad)
                    face_box = (x1,y1,x2,y2)
                    face_img_for_model = frame[y1:y2, x1:x2]
                else:
                    # fallback: use center crop
                    h,w = frame.shape[:2]
                    side = min(h,w)
                    cx,cy = w//2, h//2
                    x1 = max(0, cx - side//2); y1 = max(0, cy - side//2)
                    face_img_for_model = frame[y1:y1+side, x1:x1+side]
            else:
                # use center crop or full frame resized
                h,w = frame.shape[:2]
                side = min(h,w)
                cx,cy = w//2, h//2
                x1 = max(0, cx - side//2); y1 = max(0, cy - side//2)
                face_img_for_model = frame[y1:y1+side, x1:x1+side]

            # inference
            label = "N/A"
            conf = 0.0
            if self.model is not None and self.transform is not None:
                try:
                    inp = self.transform(face_img_for_model)
                    inp = inp.unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        out = self.model(inp)
                        probs = F.softmax(out, dim=1).cpu().numpy()[0]  # (C,)
                    # smoothing
                    if self.smoothing:
                        self.smooth_queue.append(probs)
                        avg = np.mean(np.stack(self.smooth_queue, axis=0), axis=0)
                        probs_used = avg
                    else:
                        probs_used = probs
                    pred_idx = int(np.argmax(probs_used))
                    label = self.classes[pred_idx] if pred_idx < len(self.classes) else str(pred_idx)
                    conf = float(probs_used[pred_idx])
                    # annotate face box on frame
                    if face_box is not None:
                        x1,y1,x2,y2 = face_box
                        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,200,100), 2)
                except Exception as e:
                    # inference error; emit error once
                    self.error.emit(f"Inference error: {e}")
                    label = "err"
                    conf = 0.0

            # overlay info
            now = time.time()
            fps = 1.0 / (now - prev + 1e-8)
            prev = now
            if self.show_conf:
                text = f"{label} ({conf*100:.1f}%)"
                cv2.putText(frame, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA)
            if self.show_fps:
                cv2.putText(frame, f"FPS: {fps:.1f}", (10,65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)

            # send signals
            self.frame_ready.emit(frame)
            self.stats_ready.emit({"fps": fps, "label": label, "confidence": conf})

            # small sleep to avoid 100% CPU
            time.sleep(0.001)

        cap.release()

    def stop(self):
        self._run = False
        self.wait()

# ----------------------------
# Main Window
# ----------------------------
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Emotion Recognition — Modern UI")
        self.setMinimumSize(1100, 700)
        self.setStyleSheet(self._dark_style())

        # Left: video display
        self.video_label = QLabel()
        self.video_label.setFixedSize(800, 600)
        self.video_label.setStyleSheet("border-radius:8px; background-color: #111111;")
        self.video_label.setAlignment(Qt.AlignCenter)

        # Right: controls
        controls = self._build_controls()

        # Layouts
        main_layout = QHBoxLayout()
        main_layout.addWidget(self.video_label, 0)
        main_layout.addLayout(controls, 1)
        self.setLayout(main_layout)

        # Worker
        self.worker = InferenceWorker()
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.stats_ready.connect(self.on_stats)
        self.worker.model_loaded.connect(self.on_model_loaded)
        self.worker.error.connect(self.on_error)

        # initial camera list
        cams = list_cameras(6)
        if len(cams) == 0:
            cams = [0]
        self.cam_select.addItems([str(c) for c in cams])
        self.cam_select.setCurrentIndex(0)

        # default model label
        self.model_path = None
        self.lbl_model.setText("Model: (none)")

        # connect UI
        self.btn_load.clicked.connect(self.load_model_dialog)
        self.btn_start.clicked.connect(self.toggle_start)
        self.cam_select.currentIndexChanged.connect(self.cam_changed)
        self.res_select.currentIndexChanged.connect(self.res_changed)
        self.chk_face.toggled.connect(self.face_toggle)
        self.chk_fps.toggled.connect(self.fps_toggle)
        self.chk_conf.toggled.connect(self.conf_toggle)
        self.chk_smooth.toggled.connect(self.smooth_toggle)

        # show
        self.show()

    def _build_controls(self):
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignTop)

        # Title
        title = QLabel("Controls")
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        layout.addWidget(title)

        # Model group
        grp_model = QGroupBox("Model")
        gml = QVBoxLayout()
        self.lbl_model = QLabel("Model: (none)")
        self.lbl_model.setWordWrap(True)
        self.btn_load = QPushButton("Load model (.pth)")
        gml.addWidget(self.lbl_model)
        gml.addWidget(self.btn_load)
        grp_model.setLayout(gml)
        layout.addWidget(grp_model)

        # Camera group
        grp_cam = QGroupBox("Camera & Settings")
        gcl = QGridLayout()
        gcl.addWidget(QLabel("Camera:"), 0, 0)
        self.cam_select = QComboBox()
        gcl.addWidget(self.cam_select, 0, 1)
        gcl.addWidget(QLabel("Resolution:"), 1, 0)
        self.res_select = QComboBox()
        self.res_select.addItems(["640x480", "1280x720", "1920x1080"])
        self.res_select.setCurrentIndex(0)
        gcl.addWidget(self.res_select, 1, 1)
        grp_cam.setLayout(gcl)
        layout.addWidget(grp_cam)

        # Display toggles
        grp_disp = QGroupBox("Display")
        gdl = QVBoxLayout()
        self.chk_face = QCheckBox("Detect & crop face (recommended)")
        self.chk_face.setChecked(True)
        self.chk_fps = QCheckBox("Show FPS")
        self.chk_fps.setChecked(True)
        self.chk_conf = QCheckBox("Show confidence")
        self.chk_conf.setChecked(True)
        self.chk_smooth = QCheckBox("Temporal smoothing")
        self.chk_smooth.setChecked(True)
        gdl.addWidget(self.chk_face)
        gdl.addWidget(self.chk_fps)
        gdl.addWidget(self.chk_conf)
        gdl.addWidget(self.chk_smooth)
        grp_disp.setLayout(gdl)
        layout.addWidget(grp_disp)

        # Start button
        self.btn_start = QPushButton("Start Recognition")
        self.btn_start.setFixedHeight(45)
        layout.addWidget(self.btn_start)

        # Additional info panel
        grp_info = QGroupBox("Additional Information")
        gil = QVBoxLayout()
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setFixedHeight(200)
        gil.addWidget(self.info_text)
        grp_info.setLayout(gil)
        layout.addWidget(grp_info)

        # Stats labels
        stats_box = QHBoxLayout()
        self.stat_fps = QLabel("FPS: -")
        self.stat_conf = QLabel("Confidence: -")
        self.stat_label = QLabel("Label: -")
        for lbl in (self.stat_fps, self.stat_conf, self.stat_label):
            lbl.setStyleSheet("font-size: 14px;")
        stats_box.addWidget(self.stat_label)
        stats_box.addStretch(1)
        stats_box.addWidget(self.stat_conf)
        stats_box.addWidget(self.stat_fps)
        layout.addLayout(stats_box)

        # spacing
        layout.addStretch(1)
        return layout

    def _dark_style(self):
        return """
        QWidget { background-color: #121212; color: #e0e0e0; font-family: "Segoe UI", Arial; }
        QGroupBox { border: 1px solid #2a2a2a; margin-top: 6px; padding: 8px; border-radius:6px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px 0 3px; color: #ffffff; }
        QPushButton { background-color: #007acc; color: white; border-radius: 6px; padding: 8px; }
        QPushButton:hover { background-color: #005f99; }
        QComboBox, QCheckBox, QLabel { font-size: 13px; }
        QTextEdit { background-color: #0f0f0f; border: 1px solid #2a2a2a; color: #dcdcdc; }
        """

    # ---------- UI callbacks ----------
    def load_model_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select model checkpoint", ".", "PyTorch checkpoint (*.pth *.pt);;All files (*)")
        if not path:
            return
        self.model_path = path
        self.lbl_model.setText(f"Model: {os.path.basename(path)}")
        # attempt to load model in worker (non-blocking call)
        # worker will emit model_loaded or error
        # we pass backbone=None -> worker tries to infer from checkpoint
        self.worker.load_model(path, backbone_name=None, num_classes=7, img_size=112)

    def on_model_loaded(self, meta:dict):
        self.info_text.append(f"Model loaded: {meta.get('model_path','?')}")
        self.info_text.append(f"Backbone: {meta.get('backbone')}, img_size: {meta.get('img_size')}")

    def cam_changed(self, idx):
        # nothing immediate; will take effect on start
        self.info_text.append(f"Selected camera: {self.cam_select.currentText()}")

    def res_changed(self, idx):
        res = self.res_select.currentText()
        self.info_text.append(f"Resolution set to: {res}")

    def face_toggle(self, checked):
        self.worker.use_face = checked
        self.info_text.append(f"Face detection {'enabled' if checked else 'disabled'}")

    def fps_toggle(self, checked):
        self.worker.show_fps = checked

    def conf_toggle(self, checked):
        self.worker.show_conf = checked

    def smooth_toggle(self, checked):
        self.worker.smoothing = checked

    def toggle_start(self):
        if not hasattr(self, "_running") or not self._running:
            # Start
            cam_idx = int(self.cam_select.currentText())
            res_text = self.res_select.currentText()
            w,h = map(int, res_text.split('x'))
            self.worker.configure_camera(cam_idx, w, h)
            # take selected model if not loaded yet
            if self.model_path:
                self.worker.load_model(self.model_path, backbone_name=None, num_classes=7, img_size=112)
            # connect signals already connected in init
            self.worker.start()
            self._running = True
            self.btn_start.setText("Stop Recognition")
            self.info_text.append("Recognition started.")
        else:
            # Stop
            self.worker.stop()
            self._running = False
            self.btn_start.setText("Start Recognition")
            self.info_text.append("Recognition stopped.")

    def on_frame(self, frame_bgr:np.ndarray):
        # convert to QImage and display
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h,w,ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        # scale to label size preserving aspect
        pix = QPixmap.fromImage(qimg).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    def on_stats(self, stats:dict):
        fps = stats.get("fps", 0.0)
        conf = stats.get("confidence", 0.0)
        lbl = stats.get("label", "-")
        self.stat_fps.setText(f"FPS: {fps:.1f}")
        self.stat_conf.setText(f"Confidence: {conf*100:.1f}%")
        self.stat_label.setText(f"Label: {lbl}")
        # also append to additional info as minimal history (keep short)
        now = time.strftime("%H:%M:%S")
        self.info_text.append(f"[{now}] {lbl} ({conf*100:.1f}%) | FPS {fps:.1f}")
        # keep info length manageable
        if self.info_text.document().blockCount() > 200:
            self.info_text.clear()

    def on_error(self, msg:str):
        QMessageBox.critical(self, "Error", msg)
        self.info_text.append(f"Error: {msg}")

    def closeEvent(self, event):
        try:
            if hasattr(self, "worker") and self.worker.isRunning():
                self.worker.stop()
        except Exception:
            pass
        super().closeEvent(event)

# ----------------------------
# Run app
# ----------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    sys.exit(app.exec_())
