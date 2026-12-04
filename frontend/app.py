
import streamlit as st
import requests
import json
import time
from PIL import Image
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AERIAL INTEL | Vision Command",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Production FastAPI backend
API = "https://aerial-intel-suite.onrender.com"

# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg:#07111e;
    --panel:#0d1b2b;
    --line:#20344a;
    --cyan:#54e3df;
    --muted:#91a6bb;
}

.stApp {
    background:radial-gradient(ellipse at 80% 0%,#12304a 0%,#07111e 46%);
    color:#eaf4ff;
    font-family:'Manrope',sans-serif;
}

[data-testid="stSidebar"] {
    background:#091624;
    border-right:1px solid #20344a;
}

.block-container {
    padding-top:2rem;
    max-width:1500px;
}

h1,h2,h3 {
    font-family:'Manrope',sans-serif;
    letter-spacing:-.04em;
}

.hero {
    padding:28px 32px;
    border:1px solid #28465d;
    border-radius:22px;
    background:linear-gradient(
        115deg,
        rgba(20,54,76,.88),
        rgba(10,25,41,.88)
    );
    box-shadow:0 20px 70px #0005;
    position:relative;
    overflow:hidden;
}

.hero:after {
    content:'◉';
    position:absolute;
    right:45px;
    top:-40px;
    font-size:190px;
    color:#54e3df12;
}

.eyebrow {
    font:500 11px 'DM Mono';
    letter-spacing:3px;
    color:#54e3df;
}

.hero h1 {
    font-size:clamp(34px,4vw,58px);
    margin:10px 0 6px;
    color:#f4f9ff;
}

.hero p {
    color:#a8bed0;
    max-width:720px;
}

.metric {
    background:linear-gradient(145deg,#10263a,#0b1928);
    border:1px solid #203a50;
    padding:18px 20px;
    border-radius:16px;
    min-height:105px;
    transition:all .25s ease;
}

.metric:hover {
    transform:translateY(-4px);
    border-color:#54e3df;
    box-shadow:0 12px 30px #0004;
}

.metric .k {
    font:11px 'DM Mono';
    color:#8fa9bd;
    letter-spacing:1.5px;
}

.metric .v {
    font-size:27px;
    font-weight:800;
    color:#eafaff;
    margin-top:8px;
}

.panel {
    background:#0c1b2b;
    border:1px solid #20374d;
    border-radius:18px;
    padding:22px;
}

.smallmuted {
    color:#91a6bb;
    font-size:13px;
}

div[data-testid="stTabs"] button {
    color:#91a6bb!important;
    font-weight:700;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color:#54e3df!important;
    border-bottom-color:#54e3df!important;
}

.stButton>button {
    border-radius:11px;
    border:1px solid #54e3df;
    background:linear-gradient(110deg,#1d777e,#17465d);
    color:white;
    font-weight:800;
    padding:.65rem 1.2rem;
    transition:.2s;
}

.stButton>button:hover {
    transform:translateY(-2px);
    box-shadow:0 8px 24px #54e3df33;
    border-color:#9bffff;
}

[data-testid="stFileUploader"] {
    background:#0c1b2b;
    border:1px dashed #35617a;
    border-radius:15px;
    padding:12px;
}

hr {
    border-color:#20374d;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# API CONNECTION HANDLING
# ============================================================

def api_get(path):
    """
    Safely fetch JSON data from the FastAPI backend.

    Returns:
        (data, None) on success
        (None, error_message) on failure
    """

    url = API + path

    try:
        response = requests.get(
            url,
            timeout=(10, 45)
        )

        response.raise_for_status()

        return response.json(), None

    except requests.exceptions.Timeout:
        return None, f"Request timed out: {url}"

    except requests.exceptions.ConnectionError as e:
        return None, f"Cannot connect to backend: {e}"

    except requests.exceptions.HTTPError as e:
        return None, f"Backend HTTP error: {e}"

    except requests.exceptions.RequestException as e:
        return None, f"Request failed: {e}"

    except ValueError:
        return None, "Backend returned an invalid JSON response."


def api_post(path, files=None, params=None, timeout=180):
    """
    Safely send POST requests to the backend.
    """

    url = API + path

    try:
        response = requests.post(
            url,
            files=files,
            params=params,
            timeout=timeout
        )

        try:
            result = response.json()
        except ValueError:
            result = {
                "detail": response.text[:1000] or
                "Backend returned an invalid response."
            }

        return result, response.status_code, None

    except requests.exceptions.Timeout:
        return None, None, f"Request timed out: {url}"

    except requests.exceptions.ConnectionError as e:
        return None, None, f"Backend connection failed: {e}"

    except requests.exceptions.RequestException as e:
        return None, None, f"Request failed: {e}"


# ============================================================
# HERO SECTION
# ============================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">
        AERIAL INTELLIGENCE / COMPUTER VISION PLATFORM
    </div>

    <h1>
        See the sky.<br>
        <span style="color:#54e3df">
            Know the difference.
        </span>
    </h1>

    <p>
        AI-powered aerial object intelligence for bird and drone
        classification, detection and airspace awareness.
    </p>

    <div style="font:11px 'DM Mono';color:#54e3df;margin-top:18px">
        ● VISION SYSTEM ONLINE &nbsp; / &nbsp;
        BIRD • DRONE &nbsp; / &nbsp; MISSION CONTROL
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# BACKEND HEALTH AND DATASET STATUS
# ============================================================

health, health_error = api_get("/api/health")
ds, ds_error = api_get("/api/dataset")

classifier = bool(
    health and health.get("classifier_ready")
)

detector = bool(
    health and health.get("detector_ready")
)

api_status = (
    "ONLINE" if health is not None else "OFFLINE"
)

classifier_status = (
    "READY" if classifier else
    "NOT TRAINED" if health is not None else
    "UNKNOWN"
)

detector_status = (
    "READY" if detector else
    "NOT TRAINED" if health is not None else
    "UNKNOWN"
)


# ============================================================
# STATUS METRICS
# ============================================================

cols = st.columns(4)

metrics = [
    ("API STATUS", api_status),
    ("CLASSIFIER", classifier_status),
    ("YOLO DETECTOR", detector_status),
    ("VISION CLASSES", "02")
]

for c, (k, v) in zip(cols, metrics):
    c.markdown(
        f"""
        <div class="metric">
            <div class="k">{k}</div>
            <div class="v">{v}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.write("")


# ============================================================
# BACKEND DIAGNOSTICS
# ============================================================

if health_error:
    with st.expander(
        "Backend connection diagnostics",
        expanded=True
    ):
        st.error(health_error)
        st.code(API)
        st.caption(
            "Check the Render backend service, deployment logs "
            "and API availability."
        )

elif health is not None:
    st.success("FastAPI backend connected successfully.")


# ============================================================
# DASHBOARD TABS
# ============================================================

tabs = st.tabs([
    "◈  Live Analysis",
    "▦  Dataset Intelligence",
    "⌁  Model Operations",
    "◉  About"
])


# ============================================================
# TAB 1: LIVE ANALYSIS
# ============================================================

with tabs[0]:

    left, right = st.columns(
        [1.05, .95],
        gap="large"
    )

    with left:

        st.markdown("### Image intelligence")

        st.markdown(
            """
            <p class="smallmuted">
                Upload an aerial image to classify the object
                or run the optional bounding-box detector.
            </p>
            """,
            unsafe_allow_html=True
        )

        uploaded = st.file_uploader(
            "Drop image for analysis",
            type=["jpg", "jpeg", "png", "webp"]
        )

        mode = st.radio(
            "Analysis mode",
            [
                "Image classification",
                "Object detection (YOLOv8)"
            ],
            horizontal=True
        )

        conf = (
            st.slider(
                "Detection confidence threshold",
                .05,
                .95,
                .25,
                .05
            )
            if mode.startswith("Object")
            else .25
        )

        run = st.button(
            "RUN ANALYSIS  →",
            use_container_width=True,
            disabled=uploaded is None
        )

    with right:

        st.markdown("### Visual feed")

        if uploaded:

            img = Image.open(uploaded).convert("RGB")

            st.image(
                img,
                use_container_width=True
            )

            st.caption(
                f"{img.width} × {img.height} px  •  RGB INPUT"
            )

        else:

            st.markdown(
                """
                <div class="panel"
                    style="
                    height:320px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    text-align:center
                    ">
                    <div>
                        <div style="font-size:48px">⌁</div>
                        <div style="font:12px DM Mono;color:#54e3df">
                            AWAITING IMAGE INPUT
                        </div>
                        <p class="smallmuted">
                            Your visual feed will appear here
                        </p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # --------------------------------------------------------
    # RUN CLASSIFICATION OR OBJECT DETECTION
    # --------------------------------------------------------

    if run and uploaded:

        with st.spinner(
            "Processing image through vision pipeline..."
        ):

            uploaded.seek(0)

            endpoint = (
                "/api/classify"
                if mode == "Image classification"
                else "/api/detect"
            )

            params = (
                None
                if mode == "Image classification"
                else {"confidence": conf}
            )

            result, status_code, request_error = api_post(
                endpoint,
                files={
                    "file": (
                        uploaded.name,
                        uploaded.getvalue(),
                        uploaded.type or "application/octet-stream"
                    )
                },
                params=params,
                timeout=180
            )

            if request_error:

                st.error(request_error)

            elif status_code >= 400:

                st.error(
                    result.get(
                        "detail",
                        "Analysis failed."
                    )
                )

            elif not result.get("available", True):

                st.warning(
                    result.get(
                        "message",
                        "Model is currently unavailable."
                    )
                )

            elif mode == "Image classification":

                st.divider()

                st.markdown("### Classification result")

                try:

                    a, b, c = st.columns(3)

                    a.metric(
                        "PREDICTED OBJECT",
                        result["prediction"].upper()
                    )

                    b.metric(
                        "CONFIDENCE",
                        f'{result["confidence"]:.2f}%'
                    )

                    c.metric(
                        "MODEL",
                        result.get(
                            "architecture",
                            "—"
                        ).replace("_", " ").upper()
                    )

                    st.progress(
                        max(
                            0.0,
                            min(
                                1.0,
                                result["confidence"] / 100
                            )
                        )
                    )

                    fig = go.Figure(
                        go.Bar(
                            x=list(
                                result["probabilities"].values()
                            ),
                            y=list(
                                result["probabilities"].keys()
                            ),
                            orientation="h",
                            marker=dict(
                                color=["#54e3df", "#4d80d0"]
                            )
                        )
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=230,
                        margin=dict(
                            l=5,
                            r=5,
                            t=10,
                            b=10
                        ),
                        xaxis_title="Probability (%)"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    if result["prediction"].lower() == "drone":

                        st.warning(
                            "Drone signature identified — review "
                            "the scene and follow your operational protocol."
                        )

                    else:

                        st.info(
                            "Bird signature identified — wildlife activity detected."
                        )

                except (KeyError, TypeError, ValueError) as e:

                    st.error(
                        f"Unexpected classification response: {e}"
                    )

            else:

                st.divider()

                st.markdown("### Detection result")

                try:

                    st.metric(
                        "OBJECTS DETECTED",
                        result["count"]
                    )

                    import PIL.ImageDraw as ImageDraw

                    annotated = img.copy()

                    draw = ImageDraw.Draw(annotated)

                    for det in result["detections"]:

                        x1, y1, x2, y2 = det["box_xyxy"]

                        draw.rectangle(
                            (x1, y1, x2, y2),
                            outline=(84, 227, 223),
                            width=max(
                                3,
                                annotated.width // 350
                            )
                        )

                        label = (
                            f'{det["class"]}  '
                            f'{det["confidence"]:.1f}%'
                        )

                        draw.text(
                            (x1 + 4, max(2, y1 - 18)),
                            label,
                            fill=(84, 227, 223)
                        )

                    st.image(
                        annotated,
                        use_container_width=True,
                        caption="YOLOv8 annotated detections"
                    )

                    st.dataframe(
                        [
                            {
                                "Object": d["class"],
                                "Confidence": (
                                    f'{d["confidence"]:.2f}%'
                                ),
                                "Bounding box (x1,y1,x2,y2)": (
                                    str(d["box_xyxy"])
                                )
                            }
                            for d in result["detections"]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                except (KeyError, TypeError, ValueError) as e:

                    st.error(
                        f"Unexpected detection response: {e}"
                    )


# ============================================================
# TAB 2: DATASET INTELLIGENCE
# ============================================================

with tabs[1]:

    st.markdown("### Dataset intelligence")

    st.markdown(
        """
        <p class="smallmuted">
            Dataset inventory from the two supplied archives.
        </p>
        """,
        unsafe_allow_html=True
    )

    if ds is not None:

        try:

            cdata = ds["classification"]

            names = [
                "Train",
                "Validation",
                "Test"
            ]

            bird = [
                cdata[s]["bird"]
                for s in ["train", "valid", "test"]
            ]

            drone = [
                cdata[s]["drone"]
                for s in ["train", "valid", "test"]
            ]

            total = sum(bird) + sum(drone)

            a, b, c = st.columns(3)

            for col, (lab, val) in zip(
                [a, b, c],
                [
                    ("TOTAL CLASSIFICATION IMAGES", total),
                    ("BIRD IMAGES", sum(bird)),
                    ("DRONE IMAGES", sum(drone))
                ]
            ):

                col.markdown(
                    f"""
                    <div class="metric">
                        <div class="k">{lab}</div>
                        <div class="v">{val:,}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            fig = go.Figure()

            fig.add_bar(
                name="Bird",
                x=names,
                y=bird,
                marker_color="#54e3df"
            )

            fig.add_bar(
                name="Drone",
                x=names,
                y=drone,
                marker_color="#5686d8"
            )

            fig.update_layout(
                barmode="group",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=350
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.markdown(
                "#### Object detection inventory"
            )

            det = ds["detection"]

            st.dataframe(
                [
                    {
                        "Split": s.title(),
                        "Images": det[s]["images"],
                        "Label files": det[s]["labels"]
                    }
                    for s in ["train", "valid", "test"]
                ],
                use_container_width=True,
                hide_index=True
            )

        except (KeyError, TypeError, ValueError) as e:

            st.error(
                f"Dataset API returned an unexpected structure: {e}"
            )

            st.json(ds)

    else:

        st.warning(
            "Dataset information is currently unavailable."
        )

        if ds_error:

            st.error(
                f"Dataset API diagnostic: {ds_error}"
            )

        elif health is None:

            st.info(
                "The backend is not responding. "
                "Check the Render service."
            )

        else:

            st.info(
                "The backend is responding, but the dataset endpoint "
                "returned no usable data."
            )


# ============================================================
# TAB 3: MODEL OPERATIONS
# ============================================================

with tabs[2]:

    st.markdown("### Model operations")

    st.markdown(
        """
        <p class="smallmuted">
            Training artifacts, evaluation metrics and reproducible commands.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.code(
        """python scripts/prepare_data.py
python scripts/train_classifier.py --architecture custom_cnn --epochs 15
python scripts/train_classifier.py --architecture mobilenet_v3_small --pretrained --epochs 15
python scripts/train_yolo.py --epochs 40 --imgsz 640 --batch 8""",
        language="bash"
    )

    reports_dir = (
        Path(__file__).resolve().parents[1] / "reports"
    )

    classifier_reports = {}

    for key, label in [
        ("custom_cnn_metrics.json", "Custom CNN"),
        ("mobilenet_v3_small_metrics.json", "MobileNetV3")
    ]:

        f = reports_dir / key

        if not f.exists() and label == "MobileNetV3":

            f = reports_dir / "mobilenet_v3_metrics.json"

        if f.exists():

            try:

                classifier_reports[label] = json.loads(
                    f.read_text()
                )

            except Exception as e:

                st.warning(
                    f"Could not read {key}: {e}"
                )

    if classifier_reports:

        rows = []

        for label, d in classifier_reports.items():

            rows.append(
                {
                    "Model": label,
                    "Test accuracy": round(
                        d.get("test_accuracy", 0) * 100,
                        2
                    ),
                    "Precision": round(
                        d.get("precision_weighted", 0) * 100,
                        2
                    ),
                    "Recall": round(
                        d.get("recall_weighted", 0) * 100,
                        2
                    ),
                    "F1": round(
                        d.get("f1_weighted", 0) * 100,
                        2
                    ),
                    "Training time (s)": d.get(
                        "training_seconds",
                        0
                    )
                }
            )

        st.markdown(
            "#### Classification model comparison"
        )

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )

        if len(rows) > 1:

            fig = go.Figure()

            for metric in [
                "Test accuracy",
                "Precision",
                "Recall",
                "F1"
            ]:

                fig.add_bar(
                    name=metric,
                    x=[r["Model"] for r in rows],
                    y=[r[metric] for r in rows]
                )

            fig.update_layout(
                barmode="group",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis_title="Score (%)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        for label, d in classifier_reports.items():

            with st.expander(
                f"{label} — detailed evaluation"
            ):

                cm = d.get("confusion_matrix")

                if cm:

                    fig = px.imshow(
                        cm,
                        text_auto=True,
                        aspect="auto",
                        x=["Bird", "Drone"],
                        y=["Bird", "Drone"],
                        labels=dict(
                            x="Predicted",
                            y="Actual",
                            color="Images"
                        ),
                        title=f"{label} confusion matrix",
                        color_continuous_scale="Teal"
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                hist = d.get("history", [])

                if hist:

                    hdf = pd.DataFrame(hist)

                    fig = go.Figure()

                    for col in [
                        "train_accuracy",
                        "valid_accuracy"
                    ]:

                        if col in hdf:

                            fig.add_trace(
                                go.Scatter(
                                    x=hdf["epoch"],
                                    y=hdf[col] * 100,
                                    mode="lines+markers",
                                    name=col.replace(
                                        "_",
                                        " "
                                    ).title()
                                )
                            )

                    fig.update_layout(
                        title="Accuracy by epoch",
                        xaxis_title="Epoch",
                        yaxis_title="Accuracy (%)",
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    fig = go.Figure()

                    for col in [
                        "train_loss",
                        "valid_loss"
                    ]:

                        if col in hdf:

                            fig.add_trace(
                                go.Scatter(
                                    x=hdf["epoch"],
                                    y=hdf[col],
                                    mode="lines+markers",
                                    name=col.replace(
                                        "_",
                                        " "
                                    ).title()
                                )
                            )

                    fig.update_layout(
                        title="Loss by epoch",
                        xaxis_title="Epoch",
                        yaxis_title="Loss",
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

    else:

        st.info(
            "No classification metrics found yet. "
            "Expected reports/custom_cnn_metrics.json and "
            "reports/mobilenet_v3_small_metrics.json."
        )

    # --------------------------------------------------------
    # YOLO METRICS
    # --------------------------------------------------------

    yolo_test = reports_dir / "yolo_test_metrics.json"
    yolo_val = reports_dir / "yolo_val_metrics.json"

    for f, label in [
        (yolo_val, "YOLOv8 validation"),
        (yolo_test, "YOLOv8 held-out test")
    ]:

        if f.exists():

            try:

                d = json.loads(f.read_text())

                st.markdown(
                    f"#### {label}"
                )

                cols = st.columns(4)

                preferred = [
                    ("Precision", "metrics/precision(B)"),
                    ("Recall", "metrics/recall(B)"),
                    ("mAP@50", "metrics/mAP50(B)"),
                    ("mAP@50–95", "metrics/mAP50-95(B)")
                ]

                for c, (title, key) in zip(
                    cols,
                    preferred
                ):

                    if key in d:

                        c.metric(
                            title,
                            f"{d[key] * 100:.2f}%"
                        )

            except Exception as e:

                st.warning(
                    f"Could not read {f.name}: {e}"
                )

    st.info(
        "Training is run as a separate reproducible process. "
        "The dashboard displays saved evaluation artifacts and "
        "does not substitute untrained weights."
    )


# ============================================================
# TAB 4: ABOUT
# ============================================================

with tabs[3]:

    st.markdown("### Aerial Intel")

    st.write(
        "A full-stack computer vision solution for binary aerial "
        "image classification (Bird / Drone) with an optional "
        "YOLOv8 object detection pipeline."
    )

    st.markdown("**Core capabilities**")

    st.write(
        "- Custom CNN and transfer-learning training "
        "(MobileNetV3-Small / ResNet18)"
    )

    st.write(
        "- Image preprocessing, augmentation, early stopping "
        "and best-checkpoint saving"
    )

    st.write(
        "- Accuracy, precision, recall, F1, confusion matrix "
        "and training history"
    )

    st.write(
        "- YOLOv8 training, validation and inference with bounding boxes"
    )

    st.write(
        "- FastAPI inference backend and Streamlit command dashboard"
    )

    st.caption(
        "Use as a decision-support aid only. Validate model "
        "performance in the intended operational environment "
        "before deployment."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <hr>
    <div style="
        display:flex;
        justify-content:space-between;
        color:#718ba1;
        font:10px DM Mono
    ">
        <span>AERIAL INTEL SUITE / V1.0</span>
        <span>VISION SYSTEMS • RESEARCH BUILD</span>
        <span>PRODUCTION DASHBOARD</span>
    </div>
    """,
    unsafe_allow_html=True
)
