import os
import json
from io import BytesIO

import requests
import streamlit as st
from PIL import Image, ImageDraw

# ============================================================
# AERIAL INTEL SUITE — API CONNECTED MISSION CONTROL
# Streamlit frontend for the existing FastAPI + PyTorch + YOLO API
# ============================================================

st.set_page_config(
    page_title="Aerial Intel | Vision Command",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_API_URL = "https://aerial-intel-suite.onrender.com"
API_BASE_URL = os.getenv("AERIAL_API_URL", DEFAULT_API_URL).rstrip("/")
REQUEST_TIMEOUT = 120
IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "webp"]

# ---------------------------- Styling ----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    :root { --bg:#07111f; --panel:#0d1c2d; --line:rgba(116,169,195,.22);
            --cyan:#54e3df; --muted:#91a8bb; --white:#edf7ff; }
    html, body, [class*="css"] { font-family:'Space Grotesk',sans-serif; }
    .stApp {
      background:radial-gradient(circle at 82% 4%,rgba(25,112,145,.22),transparent 28%),
      radial-gradient(circle at 8% 35%,rgba(29,91,132,.16),transparent 32%),var(--bg);
      color:var(--white);
    }
    [data-testid="stHeader"] { background:rgba(7,17,31,.82); }
    [data-testid="stSidebar"] { background:#081522; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] * { color:var(--white); }
    .block-container { max-width:1420px; padding-top:2rem; padding-bottom:3rem; }
    h1,h2,h3,h4 { color:var(--white)!important; }
    p,label,.stMarkdown { color:#c2d2df; }
    .eyebrow { color:var(--cyan);font-family:'DM Mono',monospace;font-size:.76rem;
      letter-spacing:.22em;text-transform:uppercase;margin-bottom:14px; }
    .hero { position:relative;overflow:hidden;border:1px solid var(--line);border-radius:24px;
      padding:38px 42px;background:linear-gradient(120deg,rgba(17,54,77,.96),rgba(10,28,47,.96));
      box-shadow:0 20px 60px rgba(0,0,0,.18);margin-bottom:22px; }
    .hero:after { content:"";position:absolute;width:230px;height:230px;right:7%;top:-55px;
      border-radius:50%;border:1px solid rgba(84,227,223,.18);
      box-shadow:0 0 0 18px rgba(84,227,223,.035),0 0 0 38px rgba(84,227,223,.025); }
    .hero h1 { font-size:clamp(2.2rem,5vw,4.3rem);line-height:1.02;letter-spacing:-.045em;margin:0; }
    .hero h1 span { color:var(--cyan); }
    .hero-copy { max-width:680px;font-size:1.04rem;line-height:1.65;color:#c0d2df;margin-top:18px; }
    .hero-foot { margin-top:25px;color:var(--cyan);font-family:'DM Mono',monospace;
      font-size:.72rem;letter-spacing:.08em; }
    .metric-card { background:linear-gradient(145deg,rgba(16,38,58,.98),rgba(10,27,44,.98));
      border:1px solid var(--line);border-radius:17px;padding:19px 21px;min-height:116px; }
    .metric-label { color:var(--muted);font-family:'DM Mono',monospace;font-size:.72rem;
      letter-spacing:.13em;text-transform:uppercase; }
    .metric-value { color:var(--white);font-size:1.8rem;font-weight:700;margin-top:9px; }
    .metric-sub { color:var(--cyan);font-size:.78rem;margin-top:2px; }
    .section-title { color:var(--white);font-size:1.35rem;font-weight:650;margin:1.5rem 0 .8rem; }
    .panel { background:rgba(13,28,45,.88);border:1px solid var(--line);border-radius:18px;padding:22px; }
    .panel-kicker { color:var(--cyan);font-family:'DM Mono',monospace;font-size:.7rem;
      letter-spacing:.15em;text-transform:uppercase;margin-bottom:9px; }
    .small-note { color:var(--muted);font-size:.84rem; }
    .status-dot { display:inline-block;width:8px;height:8px;background:#4ade80;border-radius:50%;
      box-shadow:0 0 12px rgba(74,222,128,.8);margin-right:8px; }
    div.stButton>button,div.stDownloadButton>button { background:linear-gradient(90deg,#37c9cb,#54e3df);
      color:#061522;border:0;border-radius:10px;font-weight:700;min-height:2.7rem; }
    div.stButton>button:hover,div.stDownloadButton>button:hover { background:#8af5ee;color:#061522;border:0; }
    [data-testid="stFileUploader"] { background:rgba(16,38,58,.65);
      border:1px dashed rgba(84,227,223,.4);border-radius:14px;padding:12px; }
    [data-testid="stMetric"] { background:rgba(16,38,58,.7);border:1px solid var(--line);
      border-radius:14px;padding:14px; }
    hr { border-color:var(--line); }
    a { color:var(--cyan)!important; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------- API helpers ----------------------------
def api_get(path, params=None):
    response = requests.get(
        f"{API_BASE_URL}{path}", params=params, timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    return response.json()


def api_post_image(path, uploaded_file, extra_data=None):
