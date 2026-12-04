import os
import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# ============================================================
# AERIAL INTEL SUITE
# Dark mission-control dashboard | Bird vs Drone classifier
# ============================================================

st.set_page_config(
    page_title="Aerial Intel | Vision Command",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.getenv(
    "AERIAL_MODEL_PATH",
    "aerial_intel_model/aerial_intel_mobilenetv3_small.pth",
)
METADATA_PATH = os.getenv(
    "AERIAL_METADATA_PATH",
    "aerial_intel_model/model_metadata.json",
)
IMAGE_SIZE = 224
DEFAULT_CLASSES = ["bird", "drone"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# -------------------- Visual design --------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    :root {
        --bg: #07111f;
        --panel: #0d1c2d;
        --panel2: #10263a;
        --line: rgba(116, 169, 195, .22);
        --cyan: #54e3df;
        --blue: #62a9ff;
        --muted: #91a8bb;
        --white: #edf7ff;
    }

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 82% 4%, rgba(25, 112, 145, .22), transparent 28%),
          radial-gradient(circle at 8% 35%, rgba(29, 91, 132, .16), transparent 32%),
          var(--bg);
        color: var(--white);
    }
    [data-testid="stHeader"] { background: rgba(7,17,31,.82); }
    [data-testid="stSidebar"] {
        background: #081522;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: var(--white); }
    .block-container {
        max-width: 1420px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3, h4 { color: var(--white) !important; }
    p, label, .stMarkdown { color: #c2d2df; }
    .eyebrow {
        color: var(--cyan);
        font-family: 'DM Mono', monospace;
        font-size: .76rem;
        letter-spacing: .22em;
        text-transform: uppercase;
        margin-bottom: 14px;
    }
    .hero {
        position: relative;
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 24px;
        padding: 38px 42px;
        background: linear-gradient(120deg, rgba(17,54,77,.96), rgba(10,28,47,.96));
        box-shadow: 0 20px 60px rgba(0,0,0,.18);
        margin-bottom: 22px;
    }
    .hero:after {
        content: "";
        position: absolute;
