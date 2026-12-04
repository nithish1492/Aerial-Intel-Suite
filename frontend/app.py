    st.title("Dataset Intelligence")
    st.write("Verified dataset inventory from the inspected classification archive.")

    data = [
        {"Split": "Train", "Bird": 1414, "Drone": 1248, "Total": 2662},
        {"Split": "Validation", "Bird": 217, "Drone": 225, "Total": 442},
        {"Split": "Test", "Bird": 121, "Drone": 94, "Total": 215},
    ]
    st.dataframe(data, use_container_width=True, hide_index=True)

    a, b, c = st.columns(3)
    a.metric("TOTAL IMAGES", "3,319")
    b.metric("BIRD IMAGES", "1,752")
    c.metric("DRONE IMAGES", "1,567")

    st.markdown("#### Split-wise class distribution")
    st.bar_chart(
        {
            "Bird": {"Train": 1414, "Validation": 217, "Test": 121},
            "Drone": {"Train": 1248, "Validation": 225, "Test": 94},
        }
    )
    st.info(
        "This archive contains class folders (bird/drone). It does not provide "
        "YOLO bounding-box label files, so these counts describe classification images."
    )

elif page == "Model Operations":
    st.markdown('<div class="eyebrow">Mission module 03 / Model diagnostics</div>', unsafe_allow_html=True)
    st.title("Model Operations")

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel"><div class="panel-kicker">Architecture</div>'
                    '<h3>MobileNetV3 Small</h3>'
                    '<p>Transfer learning · 224 × 224 RGB input · 2 output classes</p>'
                    '</div>', unsafe_allow_html=True)
        st.write("**Execution device:**", "CUDA GPU" if torch.cuda.is_available() else "CPU")
        st.write("**Checkpoint path:**", MODEL_PATH)
    with right:
        if model is not None:
            st.success("Classifier loaded successfully")
        else:
            st.warning("Classifier is not loaded")
            st.caption(model_error)

    st.markdown("#### Training metadata")
    if metadata:
        metrics = metadata.get("test_metrics", {})
        if metrics:
            x1, x2, x3, x4 = st.columns(4)
            x1.metric("Test accuracy", f"{metrics.get('accuracy', 0)*100:.2f}%")
            x2.metric("Precision", f"{metrics.get('weighted_precision', 0):.4f}")
            x3.metric("Recall", f"{metrics.get('weighted_recall', 0):.4f}")
            x4.metric("F1-score", f"{metrics.get('weighted_f1', 0):.4f}")
        else:
            st.info("No measured evaluation metrics are present in metadata.")
        with st.expander("View model metadata"):
            st.json(metadata)
    else:
        st.info("model_metadata.json was not found. Export it from the Colab training notebook.")

elif page == "About":
    st.markdown('<div class="eyebrow">Platform information</div>', unsafe_allow_html=True)
    st.title("About Aerial Intel Suite")
    st.markdown(
        """
        <div class="panel">
          <h3>See the sky. Know the difference.</h3>
          <p>Aerial Intel Suite is a computer-vision project for identifying
          aerial images as birds or drones.</p>
          <p><b>Classification:</b> MobileNetV3 Small<br>
          <b>Frontend:</b> Streamlit<br>
          <b>Backend:</b> FastAPI<br>
          <b>Separate detection component:</b> YOLO-based</p>
          <p class="small-note">This Streamlit build runs the image-classification
          checkpoint locally. The separate YOLO detection API is not wired into
          this page.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Project resources")
    st.markdown(
        """
        - [GitHub repository](https://github.com/nithish1492/Aerial-Intel-Suite)
        - [Existing Streamlit deployment](https://aerial-intel-suite.streamlit.app/)
        - [FastAPI documentation](https://aerial-intel-suite.onrender.com/docs)
        """
    )

st.markdown(
    """
    <hr>
    <div style="text-align:center;color:#71899d;font-family:'DM Mono';font-size:.68rem;letter-spacing:.12em">
      AERIAL INTEL SUITE &nbsp; • &nbsp; COMPUTER VISION &nbsp; • &nbsp; MISSION CONTROL
    </div>
    """,
    unsafe_allow_html=True,
)
