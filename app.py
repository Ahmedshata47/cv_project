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

  :root { color-scheme: light !important; }
  .stApp { background-color: #F6F4EF !important; color: #18181B !important; font-family: 'DM Sans', sans-serif; }
  header[data-testid="stHeader"], footer, #MainMenu { visibility: hidden; }
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 820px; }

  /* Mode switcher buttons (Primary = active, Secondary = inactive) */
  button[data-testid="stBaseButton-primary"],
  button[kind="primary"] {
    background-color: #D94E28 !important;
    color: #FFFFFF !important;
    border: 1.5px solid #D94E28 !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 0.5rem 1rem !important;
  }
  button[data-testid="stBaseButton-primary"] *,
  button[kind="primary"] * {
    color: #FFFFFF !important;
  }

  button[data-testid="stBaseButton-secondary"],
  button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #18181B !important;
    border: 1.5px solid #C7C0B2 !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 0.5rem 1rem !important;
  }
  button[data-testid="stBaseButton-secondary"] *,
  button[kind="secondary"] * {
    color: #18181B !important;
  }
  button[data-testid="stBaseButton-secondary"]:hover,
  button[kind="secondary"]:hover {
    border-color: #18181B !important;
    background-color: #EFECE4 !important;
  }

  /* Camera capture ("Take Photo" / "Clear photo") button — always bright & visible */
  div[data-testid="stCameraInput"] button,
  button[data-testid="stCameraInputButton"] {
    background-color: #D94E28 !important;
    color: #FFFFFF !important;
    border: none !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    opacity: 1 !important;
  }
  div[data-testid="stCameraInput"] button *,
  button[data-testid="stCameraInputButton"] * {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
  }
  div[data-testid="stCameraInput"] button:hover,
  button[data-testid="stCameraInputButton"]:hover {
    background-color: #BF411F !important;
  }

  /* File uploader dropzone & Browse/Upload button */
  section[data-testid="stFileUploaderDropzone"] {
    background-color: #EFECE4 !important;
    border: 1.5px dashed #B8B0A0 !important;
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
    fill: #FFFFFF !important;
  }

  /* Labels, checkbox & captions */
  label[data-testid="stWidgetLabel"] p,
  div[data-testid="stCheckbox"] p,
  div[data-testid="stCaptionContainer"] p {
    color: #27272A !important;
  }

  .kicker { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.14em;
            text-transform: uppercase; color: #71717A; margin-bottom: 0.25rem; }
  .title  { font-size: 2.15rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.1; margin: 0 0 0.4rem 0; color: #18181B; }
  .sub    { font-size: 0.95rem; color: #52525B; margin-bottom: 1.4rem; }

  .result-label { font-size: 2.3rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.05; margin: 0; color: #18181B; }
  .result-conf  { font-family: 'IBM Plex Mono', monospace; font-size: 0.92rem; color: #D94E28; font-weight: 600; margin: 0.2rem 0 1.05rem 0; }

  .no-face-box {
    background: #FFF6F3; border: 1.5px solid #D94E28; border-radius: 10px;
    padding: 1.2rem 1.3rem; color: #18181B;
  }
  .no-face-title { font-size: 1.25rem; font-weight: 700; color: #B93815; margin: 0 0 0.35rem 0; }
  .no-face-body  { font-size: 0.9rem; color: #3F3F46; line-height: 1.5; margin: 0; }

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


@st.cache_resource(show_spinner="Loading face detector...")
def load_face_detector():
    if not os.path.exists(YUNET_PATH):
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    return cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), score_threshold=0.58)


def _run_yunet(bgr, detector):
    h, w = bgr.shape[:2]
    scale = 480.0 / max(h, w)
    nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh))
    detector.setInputSize((nw, nh))
    _, faces = detector.detect(resized)
    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda f: f[2] * f[3])
    bx = int(best[0] / scale)
    by = int(best[1] / scale)
    bw = int(best[2] / scale)
    bh = int(best[3] / scale)
    score = float(best[-1])
    return (bx, by, bw, bh, score)


def detect_face(pil_img, pad=0.25):
    """Strictly verify a face exists before running FER. Returns (found, crop_img, boxed_img, score)."""
    rgb = np.array(pil_img)
    if rgb.mean() < 5.0:
        return False, None, pil_img, 0.0

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    detector = load_face_detector()

    # Pass 1: direct detection on original frame
    res = _run_yunet(bgr, detector)

    # Pass 2: border-padded fallback for tight face crops (e.g. AffectNet portraits)
    if res is None:
        pb_x, pb_y = int(W * 0.25), int(H * 0.25)
        padded = cv2.copyMakeBorder(bgr, pb_y, pb_y, pb_x, pb_x, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        res_pad = _run_yunet(padded, detector)
        if res_pad is not None:
            bx, by, bw, bh, score = res_pad
            res = (bx - pb_x, by - pb_y, bw, bh, score)

    if res is None:
        return False, None, pil_img, 0.0

    x, y, w, h, score = res
    x1_box, y1_box = max(0, x), max(0, y)
    x2_box, y2_box = min(W, x + w), min(H, y + h)
    if (x2_box - x1_box) < 20 or (y2_box - y1_box) < 20:
        return False, None, pil_img, 0.0

    # Cropped face with margin
    dx, dy = int(w * pad), int(h * pad)
    cx1, cy1 = max(0, x - dx), max(0, y - dy)
    cx2, cy2 = min(W, x + w + dx), min(H, y + h + dy)
    crop_img = Image.fromarray(rgb[cy1:cy2, cx1:cx2])

    # Full frame with subtle vermilion detection box
    boxed = rgb.copy()
    thick = max(2, int(min(H, W) * 0.006))
    cv2.rectangle(boxed, (x1_box, y1_box), (x2_box, y2_box), (217, 78, 40), thick)
    return True, crop_img, Image.fromarray(boxed), score


def predict(model, pil_img):
    arr = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
    # EfficientNetV2-S expects [0, 255] inputs by default in Keras.
    # If your Kaggle training pipeline divided images by 255.0, uncomment below:
    # arr = arr / 255.0
    probs = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    order = np.argsort(probs)[::-1]
    return [(CLASSES[i], float(probs[i])) for i in order]


# --- Header ---
st.markdown('<div class="kicker">EfficientNetV2-S · AffectNet 8-Class</div>', unsafe_allow_html=True)
st.markdown('<h1 class="title">Facial Expression Reader</h1>', unsafe_allow_html=True)
st.markdown('<div class="sub">Upload a portrait or capture a live frame. A face check runs before every prediction.</div>', unsafe_allow_html=True)

if "mode" not in st.session_state:
    st.session_state.mode = "upload"
if "history" not in st.session_state:
    st.session_state.history = []

# --- High-contrast 2-button mode switcher ---
b1, b2 = st.columns(2, gap="small")
with b1:
    if st.button("Upload image", width="stretch",
                 type="primary" if st.session_state.mode == "upload" else "secondary"):
        st.session_state.mode = "upload"
        st.rerun()
with b2:
    if st.button("Camera snapshot", width="stretch",
                 type="primary" if st.session_state.mode == "camera" else "secondary"):
        st.session_state.mode = "camera"
        st.rerun()

st.write("")
raw_file = None
if st.session_state.mode == "upload":
    raw_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
else:
    raw_file = st.camera_input("Take a snapshot", label_visibility="collapsed")

auto_crop = st.checkbox("Auto-crop detected face (recommended for webcam or wide photos)", value=True)

# --- Strict Face Check + Prediction ---
if raw_file is not None:
    img = Image.open(raw_file).convert("RGB")
    is_black_frame = np.array(img).mean() < 5.0
    found, crop_img, boxed_img, det_score = detect_face(img)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    col_img, col_out = st.columns([1.0, 1.15], gap="large")

    if not found:
        with col_img:
            st.image(img, width="stretch")
            st.caption("No face detected · Prediction skipped")
        with col_out:
            reason = (
                "The camera returned a black frame. Check your browser camera permission, physical webcam shutter, or another app using the camera."
                if is_black_frame else
                "No human face was detected in this image. Emotion prediction is skipped so the model never guesses on non-face photos. Try a clear, front-facing portrait."
            )
            st.markdown(f"""
            <div class="no-face-box">
              <div class="no-face-title">No face detected</div>
              <p class="no-face-body">{reason}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        model = load_model()
        infer_img = crop_img if auto_crop else img
        display_img = crop_img if auto_crop else boxed_img
        ranked = predict(model, infer_img)
        top_label, top_prob = ranked[0]

        with col_img:
            st.image(display_img, width="stretch")
            mode_note = "Cropped face · 300×300" if auto_crop else "Full frame · 300×300"
            st.caption(f"Face verified ({det_score * 100:.0f}%) · {mode_note}")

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
            thumb = crop_img.copy()
            thumb.thumbnail((220, 220))
            st.session_state.history.insert(0, {"sig": sig, "img": thumb, "label": top_label, "prob": top_prob})
            st.session_state.history = st.session_state.history[:5]

# --- Session Filmstrip ---
if len(st.session_state.history) > 1:
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="strip-title">Session filmstrip</div>', unsafe_allow_html=True)
    cols = st.columns(len(st.session_state.history))
    for c, item in zip(cols, st.session_state.history):
        with c:
            st.image(item["img"], width="stretch")
            st.markdown(f'<div class="thumb-cap">{item["label"]} · {item["prob"]*100:.0f}%</div>', unsafe_allow_html=True)
