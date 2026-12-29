import html, json, os
import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps
from tensorflow import keras
from tensorflow.keras import layers
from ultralytics import YOLO

st.set_page_config(page_title="AvianLens", page_icon="🪶", layout="wide")

@st.cache_resource(show_spinner="Loading models...")
def load_models():
    if not os.path.exists("bird_model_combined.keras"):
        import urllib.request
        url = "https://github.com/rohitkathe76-del/Avianlens-Bird-Classification/releases/download/v1/bird_model_combined.keras"
        urllib.request.urlretrieve(url, "bird_model_combined.keras")
    model = keras.models.load_model("bird_model_combined.keras")
    with open("class_names.json") as f:
        class_names = json.load(f)
    features = {}
    if os.path.exists("features.json"):
        with open("features.json") as f:
            features = json.load(f)
    
    base = [l for l in model.layers if "efficientnet" in l.name][0]
    gap = [l for l in model.layers if isinstance(l, layers.GlobalAveragePooling2D)][0]
    drop = [l for l in model.layers if isinstance(l, layers.Dropout)][0]
    dense = [l for l in model.layers if isinstance(l, layers.Dense)][-1]
    detector = YOLO("yolo26n.pt")
    return class_names, features, base, gap, drop, dense, detector

class_names, features, base, gap, drop, dense, detector = load_models()

def key(name):
    return " ".join(name.lower().replace("_", " ").replace("-", " ").split())

def classify(crop):
    img = tf.image.resize(crop, (224, 224))
    with tf.GradientTape() as tape:
        feats = base(img[None], training=False)
        preds = dense(drop(gap(feats), training=False))
        score = preds[:, tf.argmax(preds[0])]
    weights = tf.reduce_mean(tape.gradient(score, feats), axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(feats[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], crop.shape[:2]).numpy()[..., 0]
    heat = matplotlib.colormaps["inferno"](cam)[..., :3] * 255
    return preds[0].numpy(), (0.55 * crop + 0.45 * heat).astype("uint8")

def bar(label, pct):
    return (f'<div class="row"><span>{html.escape(label)}</span><b>{pct:.0f}%</b></div>'
            f'<div class="track"><div style="width:{pct:.0f}%"></div></div>')

def card(number, probs):
    order = np.argsort(probs)[::-1][:3]
    best = order[0]
    conf = probs[best] * 100
    sure = conf >= 50
    title = class_names[best] if sure else "Not sure"
    out = (f'<div class="card"><small>BIRD {number}</small><h2>{html.escape(title)}</h2>'
           f'<span class="badge {"" if sure else "low"}">Confidence {conf:.1f}%</span>'
           '<h4>Top 3 matches</h4>')
    out += "".join(bar(class_names[i], probs[i] * 100) for i in order)
    if sure:
        traits = features.get(key(class_names[best]))
        out += "<h4>Typical features of this species</h4>"
        if traits:
            out += '<div class="grid">' + "".join(
                f'<div class="trait"><em>{html.escape(part)}</em>{bar(value, pct)}</div>'
                for part, value, pct in traits) + "</div><small>Source: CUB-200 attributes</small>"
        else:
            out += "<p>No feature data for this species.</p>"
    return out + "</div>"

STYLE = """<style>
.gradio-container{max-width:1200px!important;margin:auto!important}
.hero{padding:28px 32px;border-radius:14px;background:#0f172a;border-left:5px solid #14b8a6}
.hero h1{margin:0;font-size:2rem;color:#fff!important}.hero p{margin:6px 0 0;color:#cbd5e1!important}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.stat,.card{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:16px}
.stat b{display:block;font-size:1.3rem;color:#2dd4bf}.stat span{color:#94a3b8;font-size:.85rem}
.card{padding:22px;margin-bottom:14px}.card,.card *{color:#e2e8f0}
.card h2{margin:4px 0 10px;font-size:1.6rem}
.card h4{margin:20px 0 10px;font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;color:#5eead4}
.badge{background:#134e4a;padding:4px 12px;border-radius:6px;font-size:.85rem}.badge.low{background:#78350f}
.row{display:flex;justify-content:space-between;gap:8px;font-size:.9rem}
.track{height:5px;background:#1e293b;border-radius:9px;margin:4px 0 9px}
.track div{height:100%;border-radius:9px;background:#14b8a6}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}
.trait{background:#1e293b;border-radius:8px;padding:10px}
.trait em{display:block;font-size:.72rem;font-style:normal;text-transform:uppercase;color:#94a3b8}
.trait .track{background:#334155;margin-bottom:0}
footer{display:none!important}
</style>"""

st.html(STYLE + '<div class="hero"><h1>AvianLens</h1>'
        '<p>Bird detection and species identification from a photo</p></div>')
st.html('<div class="stats">'
        f'<div class="stat"><b>{len(class_names)}</b><span>Classes</span></div>'
        '<div class="stat"><b>YOLO26</b><span>Bird detection</span></div>'
        '<div class="stat"><b>EfficientNetB0</b><span>Species classification</span></div>'
        '<div class="stat"><b>Grad-CAM</b><span>Visual explanation</span></div></div>')

left, right = st.columns([5, 6], gap="large")
with left:
    upload = st.file_uploader("Bird photo", type=["jpg", "jpeg", "png", "webp"])
    with st.expander("Use camera instead"):
        shot = st.camera_input("Take a photo") if st.toggle("Turn camera on") else None

source = shot or upload
if source is None:
    right.info("Upload a photo to see the results.")
    st.stop()

picture = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
picture.thumbnail((1280, 1280))  # saves memory
boxes = detector(picture, classes=[14], conf=0.25, verbose=False)[0].boxes.xyxy.tolist()
if not boxes:
    left.image(picture)
    right.warning("No bird found. Try a closer, clearer photo.")
    st.stop()

boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:5]
marked = picture.copy()
draw = ImageDraw.Draw(marked)
cards, heatmap = "", None
for n, (x1, y1, x2, y2) in enumerate(boxes, 1):
    px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    crop = picture.crop((int(max(x1 - px, 0)), int(max(y1 - py, 0)),
                         int(min(x2 + px, picture.width)), int(min(y2 + py, picture.height))))
    probs, overlay = classify(np.array(crop))
    if heatmap is None:
        heatmap = overlay
    draw.rectangle((x1, y1, x2, y2), outline="#2dd4bf", width=max(3, picture.width // 200))
    draw.text((x1 + 6, y1 + 4), str(n), fill="#2dd4bf", font_size=max(16, picture.width // 30))
    cards += card(n, probs)

with left:
    tab1, tab2 = st.tabs(["Detected birds", "Where the model looked"])
    tab1.image(marked)
    tab2.image(heatmap)
right.html(STYLE + cards)
