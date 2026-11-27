
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import tempfile
import os
import io

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Helmet Detection",
    page_icon="🪖🏍️",
    layout="wide"
)

# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #0b1628;
    color: white;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
}

h1 {
    text-align: center;
    color: white;
    font-size: 38px !important;
}

.subtitle {
    text-align: center;
    color: #9eb4d0;
    margin-bottom: 30px;
}

div[data-testid="stMetric"] {
    background: #172b47;
    border: 1px solid #294568;
    padding: 18px;
    border-radius: 12px;
}

.stButton button {
    background: #1677ff;
    color: white;
    border: none;
    border-radius: 8px;
    width: 100%;
    font-weight: bold;
}

.stButton button:hover {
    background: #005bd1;
    color: white;
}

[data-testid="stFileUploader"] {
    background: #142943;
    border: 1px dashed #4388c9;
    border-radius: 12px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return YOLO("best.pt")


model = load_model()

# Correct class names for bounding-box labels.
# Assumes class IDs: 0 = Helmet, 1 = No Helmet, 2 = License Plate.
model.model.names = {
    0: "Helmet",
    1: "No Helmet",
    2: "License Plate"
}


# ---------------- COUNT OBJECTS ----------------

def count_objects(result):

    counts = {
        "Helmet": 0,
        "No Helmet": 0,
        "License Plate": 0
    }

    for box in result.boxes:

        class_id = int(box.cls.item())
        name = str(model.names[class_id]).lower().strip()

        if "helmet" in name and "no" not in name:
            counts["Helmet"] += 1

        elif "no" in name and "helmet" in name:
            counts["No Helmet"] += 1

        elif "license" in name or "plate" in name:
            counts["License Plate"] += 1

    return counts


# ---------------- SHOW COUNTS ----------------

def show_counts(counts):

    st.markdown("### 📊 Detection Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("🪖 Helmet", counts["Helmet"])
    col2.metric("⚠️ No Helmet", counts["No Helmet"])
    col3.metric("🔢 License Plate", counts["License Plate"])


# ---------------- HEADER ----------------

st.markdown("""
<h1>🪖 Helmet Detection</h1>
<p class="subtitle">
AI-powered Helmet and License Plate Detection
</p>
""", unsafe_allow_html=True)


# ---------------- SELECT INPUT ----------------

choice = st.radio(
    "Select Input Type",
    ["🖼️ Image", "🎥 Video"],
    horizontal=True
)

st.divider()


# ==================================================
# IMAGE DETECTION
# ==================================================

if choice == "🖼️ Image":

    st.markdown("### 🖼️ Image Detection")

    uploaded_file = st.file_uploader(
        "📤 Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        if st.button("🔍 Detect Objects"):

            with st.spinner("Detecting objects..."):

                result = model.predict(
                    image,
                    conf=0.25,
                    iou=0.45,
                    max_det=100,
                    verbose=False
                )[0]

                counts = count_objects(result)

                # Original Ultralytics bounding-box appearance
                annotated = result.plot(
                    font_size=0.4,
                    line_width=2
                )

                annotated = cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                )

            st.success("✅ Detection Completed!")

            st.markdown("### 🎯 Detection Output")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**📷 Original Image**")
                st.image(
                    image,
                    use_container_width=True
                )

            with col2:
                st.markdown("**🔍 Detected Image**")
                st.image(
                    annotated,
                    use_container_width=True
                )

            show_counts(counts)

            output = io.BytesIO()

            Image.fromarray(annotated).save(
                output,
                format="JPEG"
            )

            st.download_button(
                "📥 Download Detected Image",
                data=output.getvalue(),
                file_name="helmet_detection.jpg",
                mime="image/jpeg"
            )

        else:

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )


# ==================================================
# VIDEO DETECTION
# ==================================================

else:

    st.markdown("### 🎥 Video Detection")

    uploaded_video = st.file_uploader(
        "📤 Upload a video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button("🔍 Detect Objects"):

            input_path = None
            output_path = None
            cap = None
            out = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_input:

                    temp_input.write(
                        uploaded_video.getvalue()
                    )

                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    raise ValueError("Unable to open video.")

                fps = cap.get(cv2.CAP_PROP_FPS) or 25

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                temp_output = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                )

                output_path = temp_output.name
                temp_output.close()

                out = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height)
                )

                counts = {
                    "Helmet": 0,
                    "No Helmet": 0,
                    "License Plate": 0
                }

                progress = st.progress(0)
                frame_number = 0

                with st.spinner("Processing video..."):

                    while True:

                        ret, frame = cap.read()

                        if not ret:
                            break

                        result = model.predict(
                            frame,
                            conf=0.25,
                            iou=0.45,
                            max_det=100,
                            verbose=False
                        )[0]

                        frame_counts = count_objects(result)

                        for name in counts:
                            counts[name] += frame_counts[name]

                        # Original Ultralytics bounding-box appearance
                        annotated_frame = result.plot(
                            font_size=0.4,
                            line_width=2
                        )

                        out.write(annotated_frame)

                        frame_number += 1

                        if total_frames > 0:
                            progress.progress(
                                min(frame_number / total_frames, 1.0)
                            )

                cap.release()
                cap = None

                out.release()
                out = None

                st.success("✅ Video Detection Completed!")

                show_counts(counts)

                st.markdown("### 🎬 Detection Output")

                with open(output_path, "rb") as video:
                    video_bytes = video.read()

                st.video(video_bytes)

                st.download_button(
                    "📥 Download Detected Video",
                    data=video_bytes,
                    file_name="helmet_detection.mp4",
                    mime="video/mp4"
                )

            except Exception as e:

                st.error(f"Error: {e}")

            finally:

                if cap is not None:
                    cap.release()

                if out is not None:
                    out.release()

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

                if output_path and os.path.exists(output_path):
                    os.remove(output_path)
