
import streamlit as st
import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model

# Page configuration
st.set_page_config(
    page_title="AI Digit Recognizer",
    page_icon="✍️",
    layout="centered"
)


st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #101014;
    color: #F5F5F7;
}

/* Main content width */
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}

/* Headings */
h1, h2, h3 {
    color: #F5F5F7 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #A855F7);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #1B1B24;
    border: 1px solid #343444;
    padding: 18px;
    border-radius: 14px;
}

/* Dividers */
hr {
    border-color: #343444;
}

</style>
""", unsafe_allow_html=True)


# Load trained CNN model
@st.cache_resource
def load_cnn():
    return load_model("mnist_cnn_model.keras")

model = load_cnn()
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Title
st.markdown("""
# ✍️ DigitAI
### Handwritten Digit Recognition System

Draw a digit, let the CNN model recognize it, 
and explore its prediction confidence.

---
""")

st.divider()


history = st.session_state.prediction_history

total_predictions = len(history)

if total_predictions > 0:
    confidences = [
        float(item["Confidence"].replace("%", ""))
        for item in history
    ]

    average_confidence = sum(confidences) / len(confidences)

    digits = [item["Predicted Digit"] for item in history]
    most_common_digit = max(set(digits), key=digits.count)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total_predictions)
    col2.metric("Average Confidence", f"{average_confidence:.2f}%")
    col3.metric("Most Predicted Digit", most_common_digit)

else:
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", 0)
    col2.metric("Average Confidence", "0%")
    col3.metric("Most Predicted Digit", "—")


# Drawing canvas
st.subheader("Draw your digit below")

canvas_result = st_canvas(
    fill_color="rgba(0, 0, 0, 0)",
    stroke_width=18,
    stroke_color="#FFFFFF",
    background_color="#000000",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="digit_canvas",
    update_streamlit=True,
    return_image_data=True
)

# Prediction button
if st.button("🔍 Predict Digit", type="primary"):

    if canvas_result.image_data is None:
        st.warning("Please draw a digit first.")

    else:
        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        ).convert("L")



        # Find digit boundaries
        image = image.point(
            lambda p: 255 if p > 30 else 0
        )

        bbox = image.getbbox()

        if bbox is None:
            st.warning("Canvas is blank. Please draw a digit.")

        else:
            digit = image.crop(bbox)

            # Resize while preserving aspect ratio
            digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

            # Place digit in 28x28 image
            processed = Image.new("L", (28, 28), 0)

            x = (28 - digit.width) // 2
            y = (28 - digit.height) // 2

            processed.paste(digit, (x, y))

            # Normalize image
            input_image = np.array(
                processed, dtype="float32"
            ) / 255.0

            input_image = input_image.reshape(1, 28, 28, 1)

            # Predict
            predictions = model.predict(
                input_image, verbose=0
            )[0]

            predicted_digit = int(np.argmax(predictions))
            confidence = float(np.max(predictions)) * 100
            st.session_state.prediction_history.append({
                "Attempt": len(st.session_state.prediction_history) + 1,
                "Predicted Digit": predicted_digit,
                "Confidence": f"{confidence:.2f}%"
            })

            st.divider()

            st.subheader("🎯 Prediction Result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.markdown(f"""
                <div style="
                    background: #211B35;
                    border: 1px solid #8B5CF6;
                    border-radius: 16px;
                    padding: 25px;
                    text-align: center;
                ">
                    <p style="color:#C4B5FD;">PREDICTED DIGIT</p>
                    <h1 style="color:#A78BFA; font-size:65px;">
                        {predicted_digit}
                    </h1>
                </div>
                """, unsafe_allow_html=True)

            with result_col2:
                st.markdown(f"""
                <div style="
                    background: #211B35;
                    border: 1px solid #8B5CF6;
                    border-radius: 16px;
                    padding: 25px;
                    text-align: center;
                ">
                    <p style="color:#C4B5FD;">MODEL CONFIDENCE</p>
                    <h1 style="color:#A78BFA; font-size:40px;">
                        {confidence:.2f}%
                    </h1>
                </div>
                """, unsafe_allow_html=True)


            # Show processed image
            st.subheader("Processed Image")
            st.image(
                processed,
                width=180,
                caption="28 × 28 model input"
            )

            # Probability distribution
            st.subheader("Probability Distribution")

            probability_df = pd.DataFrame({
                "Digit": [str(i) for i in range(10)],
                "Probability (%)": predictions * 100
            })

            st.subheader("📊 Prediction Probability")

            st.markdown(
                "See how confident the model is for each possible digit."
            )

            st.bar_chart(
                probability_df.set_index("Digit"),
                height=300,
                use_container_width=True
            )

st.divider()

with st.expander("🧠 About the AI Model"):

    st.write("**Model:** Convolutional Neural Network (CNN)")
    st.write("**Dataset:** MNIST Handwritten Digits")
    st.write("**Training Images:** 60,000")
    st.write("**Testing Images:** 10,000")
    st.write("**Training Epochs:** 5")
    st.write("**Test Accuracy:** 98.99%")
    st.write("**Optimizer:** Adam")
    st.write("**Loss Function:** Sparse Categorical Crossentropy")


st.caption(
    "Powered by TensorFlow CNN | Trained on the MNIST dataset"
)

st.divider()

st.subheader("📊 Prediction History")

if st.session_state.prediction_history:
    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("🗑️ Clear History"):
        st.session_state.prediction_history = []
        st.rerun()
else:
    st.info("No predictions yet. Draw a digit to get started!")

