"""Streamlit demo for the GEOPOINT point-cloud classifier.

Pick one of the bundled ModelNet10 test clouds (or step through them), see it rendered
in 3D, and read off the model's prediction and class probabilities. The geometry-aware
model is used when its weights are present, otherwise the xyz model.
"""
import os
import sys
import json
import numpy as np
import streamlit as st
import torch
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from geopoint.model import PointNet          # noqa: E402
from geopoint.data import CLASSES            # noqa: E402

st.set_page_config(page_title="GEOPOINT", layout="wide")


@st.cache_resource
def load_model(feat):
    in_ch = 9 if feat == "geo" else 3
    m = PointNet(in_ch=in_ch, n_classes=len(CLASSES))
    w = os.path.join(ROOT, "results", "model_%s.pt" % feat)
    m.load_state_dict(torch.load(w, map_location="cpu"))
    m.eval()
    return m


@st.cache_data
def load_examples():
    d = np.load(os.path.join(ROOT, "results", "examples.npz"))
    return d["xyz"], d["geo"], d["y"]


st.title("GEOPOINT — point-cloud classification on ModelNet10")
st.caption("A lightweight PointNet. Geometry-aware variant adds local covariance "
           "features (linearity, planarity, scattering) and surface normals.")

feat = "geo" if os.path.exists(os.path.join(ROOT, "results", "model_geo.pt")) else "xyz"
try:
    model = load_model(feat)
    xyz, geo, y = load_examples()
    acc = None
    jf = os.path.join(ROOT, "results", "%s.json" % feat)
    if os.path.exists(jf):
        acc = json.load(open(jf)).get("best_acc")
except Exception as exc:
    st.error("Train the model first: python experiments/run.py --data-dir <ModelNet10> "
             "--feat geo.  (%s)" % exc)
    st.stop()

left, right = st.columns([1, 1])
with left:
    i = st.slider("Test cloud", 0, len(y) - 1, 0)
    st.write("Ground truth: **%s**" % CLASSES[y[i]])
    st.write("Model in use: **%s**  (test accuracy %.1f%%)"
             % (feat, 100 * acc if acc else float("nan")))

    x = xyz[i]
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x[:, 0], x[:, 2], x[:, 1], s=3, c=x[:, 1], cmap="viridis")
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    st.pyplot(fig)

with right:
    inp = np.concatenate([xyz[i], geo[i]], axis=1) if feat == "geo" else xyz[i]
    with torch.no_grad():
        logits = model(torch.from_numpy(inp[None].astype(np.float32)))
        prob = torch.softmax(logits, dim=1).numpy()[0]
    pred = int(prob.argmax())
    st.subheader("Prediction: %s" % CLASSES[pred])
    st.write("Confidence: %.1f%%" % (100 * prob[pred]))
    order = np.argsort(prob)[::-1]
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    ax2.barh([CLASSES[j] for j in order][::-1], [prob[j] for j in order][::-1],
             color="#4C72B0")
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("probability")
    fig2.tight_layout()
    st.pyplot(fig2)
