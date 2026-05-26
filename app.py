import streamlit as st
import tempfile
import cv2

from inference import predict_image
from analytics import create_chart

st.set_page_config(
    page_title="Smart Parking AI",
    layout="wide"
)

st.title("🚗 Smart Parking AI System")

# ─────────────────────────────
# SIDEBAR
# ─────────────────────────────

st.sidebar.header("Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,  # ابدأ من 0.05
    max_value=1.0,
    value=0.10,      # القيمة الافتراضية 0.15
    step=0.05
)

show_labels = st.sidebar.checkbox(
    "Show Labels",
    True
)

show_boxes = st.sidebar.checkbox(
    "Show Boxes",
    True
)

uploaded = st.file_uploader(
    "Upload Parking Image",
    type=["jpg", "png", "jpeg"]
)

# ─────────────────────────────
# MAIN
# ─────────────────────────────

if uploaded:

    temp_file = tempfile.NamedTemporaryFile(delete=False)

    temp_file.write(uploaded.read())

    with st.spinner("Running AI Detection..."):

        result = predict_image(
            temp_file.name,
            confidence,
            show_labels,
            show_boxes
        )

    image_rgb = cv2.cvtColor(
        result["image"],
        cv2.COLOR_BGR2RGB
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        st.image(
            image_rgb,
            caption="Detection Result",
            use_container_width=True
        )

    with col2:

        st.metric(
            "Occupied",
            result["occupied"]
        )

        st.metric(
            "Empty",
            result["empty"]
        )

        st.metric(
            "Total",
            result["total"]
        )

        st.metric(
            "Occupancy %",
            f"{result['occupancy_rate']:.1f}%"
        )

        fig = create_chart(
            result["occupied"],
            result["empty"]
        )

        st.pyplot(fig)