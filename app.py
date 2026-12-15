import os
import urllib.request
import cv2
import keras
import numpy as np
import streamlit as st
from PIL import Image

MODEL_URL = "https://github.com/Ahmedshata47/cv_project/releases/download/v1.0/fer_model.keras"
MODEL_PATH = "fer_model.keras"
YUNET_URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
YUNET_PATH = "face_detection_yunet.onnx"
IMG_SIZE = 300
CLASSES = ["Anger", "Contempt", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

st.set_page_config(page_title="FER Studio", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=IBM+Plex+Mono:wght@400;600&display=swap');

  .stApp { background-color: #F6F4EF; color: #18181B; font-family: 'DM Sans', sans-serif; }
  header[data-testid="stHeader"], footer, #MainMenu { visibility: hidden; }
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 820px; }

  /* Tabs: clearly legible even in browser dark mode */
  button[data-baseweb="tab"] p { color: #52525B !important; font-weight: 500 !important; }
  button[data-baseweb="tab"][aria-selected="true"] p { color: #18181B !important; font-weight: 700 !important; }
  div[data-baseweb="tab-highlight"] { background-color: #D94E28 !important; }
  div[data-baseweb="tab-border"] { background-color: #DED9CE !important; }

  /* Camera input "Take Photo" & "Clear photo" button */
  div[data-testid="stCameraInput"] button {
    background-color: #D94E28 !important;
    color: #FFFFFF !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 0 0 8px 8px !important;
  }
  div[data-testid="stCameraInput"] button * {
    color: #FFFFFF !important;
  }
  div[data-testid="stCameraInput"] button:hover {
    background-color: #BF411F !important;
  }

  /* File uploader dropzone & Browse button */
  section[data-testid="stFileUploaderDropzone"] {
    background-color: #EFECE4 !important;
    border: 1.5px dashed #C7C0B2 !important;
    color: #18181B !important;
  }
  section[data-testid="stFileUploaderDropzone"] span,
  section[data-testid="stFileUploaderDropzone"] small {
    color: #3F3F46 !important;
  }
  section[data-testid="stFileUploaderDropzone"] button {
    background-color: #18181B !important;
    color: #FFFFFF !important;
    border: none !important;
  }
  section[data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
  }

  /* Labels & captions */
  label[data-testid="stWidgetLabel"] p,
  div[data-testid="stCheckbox"] p,
  div[data-testid="stCaptionContainer"] p {
    color: #27272A !important;
  }

  .kicker { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.14em;
            text-transform: uppercase; color: #71717A; margin-bottom: 0.25rem; }
  .title  { font-size: 2.15rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.1; margin: 0 0 0.4rem 0; color: #18181B; }
  .sub    { font-size: 0.95rem; color: #52525B; margin-bottom: 1.6rem; }

  .result-label { font-size: 2.3rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.05; margin: 0; color: #18181B; }
  .result-conf  { font-family: 'IBM Plex Mono', monospace; font-size: 0.95rem; color: #D94E28; font-weight: 600; margin: 0.2rem 0 1.1rem 0; }

  .bar-row   { display: flex; align-items: center; margin-bottom: 0.48rem; gap: 0.65rem; }
  .bar-name  { width: 78px; font-size: 0.84rem; color: #3F3F46; }
  .bar-name.top { font-weight: 700; color: #18181B; }
  .bar-track { flex: 1; height: 7px; background: #E5E1D8; border-radius: 99px; overflow: hidden; }
  .bar-fill  { height: 100%; background: #A1A1AA; border-radius: 99px; }
  .bar-fill.top { background: #D94E28; }
  .bar-pct   { width: 46px; text-align: right; font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; color: #52525B; }

  .divider { border: none; border-top: 1px solid #E2DDD3; margin: 1.8rem 0 1.2rem 0; }
  .strip-title { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.12em;
                 text-transform: uppercase; color: #71717A; margin-bottom: 0.75rem; }
  .thumb-cap { font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; color: #27272A; margin-top: 0.25rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading EfficientNetV2-S weights...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_resource
def load_face_detector():
    if not os.path.exists(YUNET_PATH):
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    return cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), score_threshold=0.6)


def crop_largest_face(pil_img, pad=0.25):
    try:
        rgb = np.array(pil_img)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H, W = bgr.shape[:2]
        small = cv2.resize(bgr, (320, 320))
        detector = load_face_detector()
        detector.setInputSize((320, 320))
        _, faces = detector.detect(small)
        if faces is None or len(faces) == 0:
            return pil_img, False
        face = max(faces, key=lambda f: f[2] * f[3])
        sx, sy = W / 320.0, H / 320.0
        x, y, w, h = int(face[0] * sx), int(face[1] * sy), int(face[2] * sx), int(face[3] * sy)
        dx, dy = int(w * pad), int(h * pad)
        x1, y1 = max(0, x - dx), max(0, y - dy)
        x2, y2 = min(W, x + w + dx), min(H, y + h + dy)
        if x2 <= x1 or y2 <= y1:
            return pil_img, False
        return Image.fromarray(rgb[y1:y2, x1:x2]), True
    except Exception:
        return pil_img, False


def predict(model, pil_img):
    arr = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
    # EfficientNetV2-S expects [0, 255] inputs by default in Keras.
    # If your Kaggle training pipeline divided images by 255.0, uncomment below:
    # arr = arr / 255.0
    probs = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    order = np.argsort(probs)[::-1]
    return [(CLASSES[i], float(probs[i])) for i in order]


st.markdown('<div class="kicker">EfficientNetV2-S · AffectNet 8-Class</div>', unsafe_allow_html=True)
st.markdown('<h1 class="title">Facial Expression Reader</h1>', unsafe_allow_html=True)
st.markdown('<div class="sub">Drop a portrait or take a live frame to inspect the emotion distribution.</div>', unsafe_allow_html=True)

tab_upload, tab_cam = st.tabs(["Upload image", "Camera snapshot"])
raw_file = None

with tab_upload:
    up = st.file_uploader("Image file", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    if up is not None:
        raw_file = up

with tab_cam:
    snap = st.camera_input("Take a snapshot", label_visibility="collapsed")
    if snap is not None:
        raw_file = snap

auto_crop = st.checkbox("Auto-crop detected face (recommended for webcam or full-body photos)", value=True)

if "history" not in st.session_state:
    st.session_state.history = []

if raw_file is not None:
    model = load_model()
    img = Image.open(raw_file).convert("RGB")
    display_img, cropped = crop_largest_face(img) if auto_crop else (img, False)
    ranked = predict(model, display_img)
    top_label, top_prob = ranked[0]

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    col_img, col_out = st.columns([1.0, 1.15], gap="large")

    with col_img:
        st.image(display_img, width="stretch")
        st.caption("Face cropped · 300×300 input" if cropped else "Full frame · 300×300 input")

    with col_out:
        st.markdown(f'<div class="result-label">{top_label}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-conf">{top_prob * 100:.1f}% confidence</div>', unsafe_allow_html=True)

        bars_html = ""
        for idx, (name, prob) in enumerate(ranked):
            cls = "top" if idx == 0 else ""
            bars_html += f"""
            <div class="bar-row">
              <div class="bar-name {cls}">{name}</div>
              <div class="bar-track"><div class="bar-fill {cls}" style="width:{prob*100:.1f}%"></div></div>
              <div class="bar-pct">{prob*100:.1f}%</div>
            </div>"""
        st.markdown(bars_html, unsafe_allow_html=True)

    sig = (raw_file.name, raw_file.size, auto_crop)
    if not st.session_state.history or st.session_state.history[0]["sig"] != sig:
        thumb = display_img.copy()
        thumb.thumbnail((220, 220))
        st.session_state.history.insert(0, {"sig": sig, "img": thumb, "label": top_label, "prob": top_prob})
        st.session_state.history = st.session_state.history[:5]

if len(st.session_state.history) > 1:
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="strip-title">Session filmstrip</div>', unsafe_allow_html=True)
    cols = st.columns(len(st.session_state.history))
    for c, item in zip(cols, st.session_state.history):
        with c:
            st.image(item["img"], width="stretch")
            st.markdown(f'<div class="thumb-cap">{item["label"]} · {item["prob"]*100:.0f}%</div>', unsafe_allow_html=True)
