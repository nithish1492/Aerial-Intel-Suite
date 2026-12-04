import os
from io import BytesIO

import requests
import streamlit as st
from PIL import Image, ImageDraw

# ============================================================
# AERIAL INTEL SUITE — API CONNECTED MISSION CONTROL
# Streamlit frontend for FastAPI + PyTorch + YOLO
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

# ---------------------------- STYLING ----------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    :root {
        --bg:#07111f;
        --panel:#0d1c2d;
        --line:rgba(116,169,195,.22);
        --cyan:#54e3df;
        --muted:#91a8bb;
        --white:#edf7ff;
    }

    html, body, [class*="css"] {
        font-family:'Space Grotesk',sans-serif;
    }

    .stApp {
        background:
        radial-gradient(circle at 82% 4%,rgba(25,112,145,.22),transparent 28%),
        radial-gradient(circle at 8% 35%,rgba(29,91,132,.16),transparent 32%),
        var(--bg);
        color:var(--white);
    }

    [data-testid="stHeader"] {
        background:rgba(7,17,31,.82);
    }

    [data-testid="stSidebar"] {
        background:#081522;
        border-right:1px solid var(--line);
    }

    [data-testid="stSidebar"] * {
        color:var(--white);
    }

    .block-container {
        max-width:1420px;
        padding-top:2rem;
        padding-bottom:3rem;
    }

    h1,h2,h3,h4 {
        color:var(--white)!important;
    }

    p,label,.stMarkdown {
        color:#c2d2df;
    }

    .eyebrow {
        color:var(--cyan);
        font-family:'DM Mono',monospace;
        font-size:.76rem;
        letter-spacing:.22em;
        text-transform:uppercase;
        margin-bottom:14px;
    }

    .hero {
        position:relative;
        overflow:hidden;
        border:1px solid var(--line);
        border-radius:24px;
        padding:38px 42px;
        background:linear-gradient(120deg,rgba(17,54,77,.96),rgba(10,28,47,.96));
        box-shadow:0 20px 60px rgba(0,0,0,.18);
        margin-bottom:22px;
    }

    .hero:after {
        content:"";
        position:absolute;
        width:230px;
        height:230px;
        right:7%;
        top:-55px;
        border-radius:50%;
        border:1px solid rgba(84,227,223,.18);
        box-shadow:0 0 0 18px rgba(84,227,223,.035),
                   0 0 0 38px rgba(84,227,223,.025);
    }

    .hero h1 {
        font-size:clamp(2.2rem,5vw,4.3rem);
        line-height:1.02;
        letter-spacing:-.045em;
        margin:0;
    }

    .hero h1 span {
        color:var(--cyan);
    }

    .hero-copy {
        max-width:680px;
        font-size:1.04rem;
        line-height:1.65;
        color:#c0d2df;
        margin-top:18px;
    }

    .hero-foot {
        margin-top:25px;
        color:var(--cyan);
        font-family:'DM Mono',monospace;
        font-size:.72rem;
        letter-spacing:.08em;
    }

    .metric-card {
        background:linear-gradient(145deg,rgba(16,38,58,.98),rgba(10,27,44,.98));
        border:1px solid var(--line);
        border-radius:17px;
        padding:19px 21px;
        min-height:116px;
    }

    .metric-label {
        color:var(--muted);
        font-family:'DM Mono',monospace;
        font-size:.72rem;
        letter-spacing:.13em;
        text-transform:uppercase;
    }

    .metric-value {
        color:var(--white);
        font-size:1.8rem;
        font-weight:700;
        margin-top:9px;
    }

    .metric-sub {
        color:var(--cyan);
        font-size:.78rem;
        margin-top:2px;
    }

    .section-title {
        color:var(--white);
        font-size:1.35rem;
        font-weight:650;
        margin:1.5rem 0 .8rem;
    }

    .panel {
        background:rgba(13,28,45,.88);
        border:1px solid var(--line);
        border-radius:18px;
        padding:22px;
    }

    .panel-kicker {
        color:var(--cyan);
        font-family:'DM Mono',monospace;
        font-size:.7rem;
        letter-spacing:.15em;
        text-transform:uppercase;
        margin-bottom:9px;
    }

    .small-note {
        color:var(--muted);
        font-size:.84rem;
    }

    .status-dot {
        display:inline-block;
        width:8px;
        height:8px;
        background:#4ade80;
        border-radius:50%;
        box-shadow:0 0 12px rgba(74,222,128,.8);
        margin-right:8px;
    }

    div.stButton>button {
        background:linear-gradient(90deg,#37c9cb,#54e3df);
        color:#061522;
        border:0;
        border-radius:10px;
        font-weight:700;
        min-height:2.7rem;
    }

    div.stButton>button:hover {
        background:#8af5ee;
        color:#061522;
        border:0;
    }

    [data-testid="stFileUploader"] {
        background:rgba(16,38,58,.65);
        border:1px dashed rgba(84,227,223,.4);
        border-radius:14px;
        padding:12px;
    }

    [data-testid="stMetric"] {
        background:rgba(16,38,58,.7);
        border:1px solid var(--line);
        border-radius:14px;
        padding:14px;
    }

    hr {
        border-color:var(--line);
    }

    a {
        color:var(--cyan)!important;
    }

    footer {
        visibility:hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------- API HELPERS ----------------------------

def api_get(path):
    response = requests.get(
        f"{API_BASE_URL}{path}",
        timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    return response.json()


def api_post_image(path, uploaded_file, extra_data=None):
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }

    response = requests.post(
        f"{API_BASE_URL}{path}",
        files=files,
        data=extra_data or {},
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()
    return response.json()


def show_api_error(exc, action="API request"):
    detail = str(exc)

    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            detail = exc.response.json().get(
                "detail",
                exc.response.text
            )
        except Exception:
            detail = exc.response.text

    st.error(f"{action} failed: {detail}")
    st.caption(
        "Check whether the FastAPI service is running and the API URL is correct."
    )


def metric_card(label, value, sub=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def find_values(payload, keys):
    if not isinstance(payload, dict):
        return None

    for key in keys:
        if key in payload:
            return payload[key]

    for value in payload.values():
        if isinstance(value, dict):
            found = find_values(value, keys)

            if found is not None:
                return found

    return None


def draw_detection_boxes(image, detections):
    rendered = image.convert("RGB").copy()
    draw = ImageDraw.Draw(rendered)

    if not isinstance(detections, list):
        return rendered

    width, height = rendered.size

    for item in detections:
        if not isinstance(item, dict):
            continue

        box = (
            item.get("box")
            or item.get("bbox")
            or item.get("xyxy")
            or item.get("bounding_box")
        )

        if isinstance(box, dict):
            coords = [
                box.get("x1"),
                box.get("y1"),
                box.get("x2"),
                box.get("y2"),
            ]

        elif isinstance(box, (list, tuple)) and len(box) >= 4:
            coords = list(box[:4])

        else:
            continue

        try:
            x1, y1, x2, y2 = [float(v) for v in coords]

            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
                x1, x2 = x1 * width, x2 * width
                y1, y2 = y1 * height, y2 * height

            label = str(
                item.get(
                    "class_name",
                    item.get("class", item.get("label", "object"))
                )
            )

            confidence = item.get("confidence", item.get("conf"))

            if confidence is not None:
                label += f" {float(confidence):.2f}"

            draw.rectangle(
                [x1, y1, x2, y2],
                outline="#54e3df",
                width=4
            )

            draw.text(
                (x1 + 4, max(0, y1 - 18)),
                label,
                fill="#54e3df"
            )

        except (TypeError, ValueError):
            continue

    return rendered


# ---------------------------- SIDEBAR ----------------------------

with st.sidebar:

    st.markdown(
        """
        <div style="padding:8px 0 22px">
            <div style="font-size:1.8rem">🛰️</div>
            <div style="font-size:1.08rem;font-weight:700;color:#edf7ff">
                AERIAL INTEL
            </div>
            <div style="font-family:'DM Mono';font-size:.65rem;
                        letter-spacing:.15em;color:#54e3df">
                VISION COMMAND
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "MISSION NAVIGATION",
        [
            "Overview",
            "Live Classification",
            "Object Detection",
            "Dataset Intelligence",
            "System Status",
            "About",
        ],
    )

    st.divider()

    api_url_input = st.text_input(
        "FastAPI base URL",
        value=API_BASE_URL
    )

    if api_url_input.strip():
        API_BASE_URL = api_url_input.strip().rstrip("/")

    st.caption("Frontend connected to FastAPI")


# ---------------------------- OVERVIEW ----------------------------

if page == "Overview":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">
                Aerial Intelligence / Computer Vision Platform
            </div>

            <h1>
                See the sky.<br>
                <span>Know the difference.</span>
            </h1>

            <div class="hero-copy">
                AI-powered aerial object intelligence for bird and drone
                classification, object detection and airspace awareness.
            </div>

            <div class="hero-foot">
                <span class="status-dot"></span>
                MISSION CONTROL / BIRD • DRONE / VISUAL INTELLIGENCE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        health = api_get("/api/health")

        api_online = health.get("status") == "operational"
        classifier_ready = bool(health.get("classifier_ready"))
        detector_ready = bool(health.get("detector_ready"))

    except Exception:
        api_online = False
        classifier_ready = False
        detector_ready = False

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "API STATUS",
            "ONLINE" if api_online else "OFFLINE",
            "FastAPI health endpoint"
        )

    with c2:
        metric_card(
            "CLASSIFIER",
            "READY" if classifier_ready else "CHECK",
            "best_classifier.pt"
        )

    with c3:
        metric_card(
            "YOLO DETECTOR",
            "READY" if detector_ready else "CHECK",
            "best_yolo.pt"
        )

    with c4:
        metric_card(
            "VISION CLASSES",
            "02",
            "BIRD / DRONE"
        )

    st.markdown(
        '<div class="section-title">Mission modules</div>',
        unsafe_allow_html=True
    )

    a, b = st.columns(2)

    with a:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-kicker">01 / Image intelligence</div>
                <h3>Bird / Drone Classification</h3>
                <p>
                    Submit an image to the existing FastAPI classifier
                    and inspect its prediction response.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with b:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-kicker">02 / Object localization</div>
                <h3>YOLO Object Detection</h3>
                <p>
                    Run the YOLO detector with a configurable confidence
                    threshold and inspect returned detections.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption("API base URL: " + API_BASE_URL)


# ---------------------------- CLASSIFICATION ----------------------------

elif page == "Live Classification":

    st.markdown(
        '<div class="eyebrow">Mission module 01 / Image classification</div>',
        unsafe_allow_html=True
    )

    st.title("Live Bird / Drone Classification")

    st.write(
        "Upload an image. The request is sent to the existing "
        "`POST /api/classify` endpoint."
    )

    uploaded = st.file_uploader(
        "Choose an aerial image",
        type=IMAGE_EXTENSIONS,
        key="classify_upload"
    )

    if uploaded:

        image = Image.open(
            BytesIO(uploaded.getvalue())
        ).convert("RGB")

        left, right = st.columns([1, 1], gap="large")

        with left:
            st.image(
                image,
                caption="Input image",
                use_container_width=True
            )

        with right:

            if st.button(
                "RUN CLASSIFICATION",
                use_container_width=True
            ):

                with st.spinner(
                    "Sending image to FastAPI classifier..."
                ):

                    try:
                        result = api_post_image(
                            "/api/classify",
                            uploaded
                        )

                        st.success("Classification response received")

                        predicted = find_values(
                            result,
                            [
                                "predicted_class",
                                "prediction",
                                "class_name",
                                "label",
                                "class",
                            ]
                        )

                        confidence = find_values(
                            result,
                            ["confidence", "score"]
                        )

                        if predicted is not None:
                            st.markdown(
                                f"### Prediction: {str(predicted).upper()}"
                            )

                        if isinstance(confidence, (int, float)):
                            confidence_value = (
                                confidence * 100
                                if confidence <= 1
                                else confidence
                            )

                            st.metric(
                                "Confidence",
                                f"{confidence_value:.2f}%"
                            )

                        st.markdown("#### Full API response")
                        st.json(result)

                    except Exception as exc:
                        show_api_error(exc, "Classification")


# ---------------------------- OBJECT DETECTION ----------------------------

elif page == "Object Detection":

    st.markdown(
        '<div class="eyebrow">Mission module 02 / YOLO visual detection</div>',
        unsafe_allow_html=True
    )

    st.title("YOLO Object Detection")

    st.write(
        "Upload an image and send it to the existing "
        "`POST /api/detect` endpoint."
    )

    uploaded = st.file_uploader(
        "Choose an image for detection",
        type=IMAGE_EXTENSIONS,
        key="detect_upload"
    )

    confidence = st.slider(
        "Detection confidence threshold",
        0.01,
        0.99,
        0.25,
        0.01
    )

    if uploaded:

        image = Image.open(
            BytesIO(uploaded.getvalue())
        ).convert("RGB")

        st.image(
            image,
            caption="Input image",
            use_container_width=True
        )

        if st.button(
            "RUN YOLO DETECTION",
            use_container_width=True
        ):

            with st.spinner("Running YOLO detection..."):

                try:
                    result = api_post_image(
                        "/api/detect",
                        uploaded,
                        extra_data={"confidence": confidence}
                    )

                    st.success("Detection response received")

                    detections = find_values(
                        result,
                        [
                            "detections",
                            "objects",
                            "predictions",
                            "results",
                        ]
                    )

                    if isinstance(detections, list):

                        annotated = draw_detection_boxes(
                            image,
                            detections
                        )

                        st.markdown("#### Detection visualization")

                        st.image(
                            annotated,
                            caption="Detection visualization",
                            use_container_width=True
                        )

                        st.metric(
                            "Detection records",
                            len(detections)
                        )

                        if detections:
                            st.dataframe(
                                [
                                    item for item in detections
                                    if isinstance(item, dict)
                                ],
                                use_container_width=True
                            )

                    st.markdown("#### Full API response")
                    st.json(result)

                except Exception as exc:
                    show_api_error(exc, "Object detection")


# ---------------------------- DATASET INTELLIGENCE ----------------------------

elif page == "Dataset Intelligence":

    st.markdown(
        '<div class="eyebrow">Mission module 03 / Dataset telemetry</div>',
        unsafe_allow_html=True
    )

    st.title("Dataset Intelligence")

    st.write(
        "Live inventory from the existing `GET /api/dataset` endpoint."
    )

    if st.button("REFRESH DATASET INVENTORY"):
        st.rerun()

    try:

        dataset = api_get("/api/dataset")

        cls = dataset.get("classification", {})
        det = dataset.get("detection", {})

        rows = []

        for split in ["train", "valid", "test"]:

            item = cls.get(split, {})

            rows.append(
                {
                    "Split": split.title(),
                    "Bird": item.get("bird", 0),
                    "Drone": item.get("drone", 0),
                    "Total": (
                        item.get("bird", 0)
                        + item.get("drone", 0)
                    ),
                }
            )

        st.markdown("#### Classification dataset")

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )

        total_bird = sum(row["Bird"] for row in rows)
        total_drone = sum(row["Drone"] for row in rows)

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Classification images",
            f"{total_bird + total_drone:,}"
        )

        m2.metric(
            "Bird images",
            f"{total_bird:,}"
        )

        m3.metric(
            "Drone images",
            f"{total_drone:,}"
        )

        st.bar_chart(
            {
                "Bird": {
                    row["Split"]: row["Bird"]
                    for row in rows
                },
                "Drone": {
                    row["Split"]: row["Drone"]
                    for row in rows
                },
            }
        )

        st.markdown("#### Object detection dataset")

        det_rows = []

        for split in ["train", "valid", "test"]:

            item = det.get(split, {})

            det_rows.append(
                {
                    "Split": split.title(),
                    "Images": item.get("images", 0),
                    "Label files": item.get("labels", 0),
                }
            )

        st.dataframe(
            det_rows,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Raw dataset API response")
        st.json(dataset)

    except Exception as exc:
        show_api_error(exc, "Dataset inventory")


# ---------------------------- SYSTEM STATUS ----------------------------

elif page == "System Status":

    st.markdown(
        '<div class="eyebrow">Mission module 04 / API diagnostics</div>',
        unsafe_allow_html=True
    )

    st.title("System Status")

    if st.button(
        "CHECK API HEALTH",
        use_container_width=True
    ):

        try:
            health = api_get("/api/health")

            st.success("FastAPI health endpoint responded")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "API status",
                str(health.get("status", "unknown")).upper()
            )

            c2.metric(
                "Classifier",
                "READY" if health.get("classifier_ready") else "NOT READY"
            )

            c3.metric(
                "YOLO detector",
                "READY" if health.get("detector_ready") else "NOT READY"
            )

            st.json(health)

        except Exception as exc:
            show_api_error(exc, "Health check")

    st.write("**API base URL:**", API_BASE_URL)

    st.write(
        "**Health endpoint:**",
        f"{API_BASE_URL}/api/health"
    )

    st.write(
        "**Swagger documentation:**",
        f"{API_BASE_URL}/docs"
    )


# ---------------------------- ABOUT ----------------------------

elif page == "About":

    st.markdown(
        '<div class="eyebrow">Platform information</div>',
        unsafe_allow_html=True
    )

    st.title("About Aerial Intel Suite")

    st.markdown(
        """
        <div class="panel">
            <h3>See the sky. Know the difference.</h3>

            <p>
                Aerial Intel Suite combines image-level Bird/Drone
                classification and YOLO-based object detection.
            </p>

            <p>
                <b>Frontend:</b> Streamlit<br>
                <b>Backend:</b> FastAPI<br>
                <b>Classifier:</b> best_classifier.pt<br>
                <b>Object detector:</b> best_yolo.pt
            </p>

            <p class="small-note">
                This frontend calls the backend endpoints provided in
                backend/main.py. Model inference remains on the backend.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### Project resources")

    st.markdown(
        "- [GitHub repository](https://github.com/nithish1492/Aerial-Intel-Suite)\n"
        "- [Deployed Streamlit app](https://aerial-intel-suite.streamlit.app/)\n"
        "- [FastAPI Swagger docs](https://aerial-intel-suite.onrender.com/docs)"
    )


# ---------------------------- FOOTER ----------------------------

st.markdown(
    """
    <hr>
    <div style="
        text-align:center;
        color:#71899d;
        font-family:'DM Mono';
        font-size:.68rem;
        letter-spacing:.12em">
        AERIAL INTEL SUITE • COMPUTER VISION • MISSION CONTROL
    </div>
    """,
    unsafe_allow_html=True,
)
