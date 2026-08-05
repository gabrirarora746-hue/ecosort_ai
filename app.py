import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
from PIL import Image
import cv2

# ============ SETUP ============
st.set_page_config(page_title="EcoSort AI", page_icon="♻️", layout="centered")

@st.cache_resource
def load_trained_model():
    return load_model("efficientnet_model.keras")

model = load_trained_model()
# Initialize session history
if "history" not in st.session_state:
    st.session_state.history = []

class_labels = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

waste_info = {
    "cardboard": {"recyclable": True, "bin": "Blue Bin (Recyclables)",
                   "tip": "Flatten boxes before disposal to save space."},
    "glass": {"recyclable": True, "bin": "Green Bin (Glass)",
               "tip": "Rinse before recycling; separate by color if required."},
    "metal": {"recyclable": True, "bin": "Blue Bin (Recyclables)",
               "tip": "Crush cans to save space; metals are infinitely recyclable."},
    "paper": {"recyclable": True, "bin": "Blue Bin (Recyclables)",
               "tip": "Keep dry; avoid recycling greasy/food-stained paper."},
    "plastic": {"recyclable": True, "bin": "Blue Bin (Recyclables)",
                 "tip": "Check the recycling symbol number before disposal."},
    "trash": {"recyclable": False, "bin": "Black Bin (General Waste)",
               "tip": "Consider if any part can be reused before discarding."}
}

CONFIDENCE_THRESHOLD = 60.0
LAST_CONV_LAYER = "top_conv"

# ============ GRAD-CAM FUNCTIONS ============
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(class_idx)

def get_gradcam_overlay(img_array_raw, heatmap):
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    superimposed = heatmap_colored * 0.4 + img_array_raw
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    return superimposed

# ============ APP UI ============
st.title("♻️ EcoSort AI")
st.write("Upload a waste image and get an instant classification with recycling recommendations.")

st.sidebar.header("ℹ️ Model Info")
st.sidebar.write("**Architecture:** EfficientNetB0 (Transfer Learning)")
st.sidebar.write("**Test Accuracy:** 88%")
st.sidebar.write("**Classes:** 6 (cardboard, glass, metal, paper, plastic, trash)")
uploaded_file = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img_pil = Image.open(uploaded_file).convert("RGB")
    img_resized = img_pil.resize((224, 224))
    img_array = keras_image.img_to_array(img_resized)
    img_array_expanded = np.expand_dims(img_array, axis=0)  # EfficientNet: no manual rescale

    # Prediction
    preds = model.predict(img_array_expanded, verbose=0)
    idx = np.argmax(preds[0])
    confidence = float(preds[0][idx] * 100)
    predicted_label = class_labels[idx]

    col1, col2 = st.columns(2)
    with col1:
        st.image(img_pil, caption="Uploaded Image", use_container_width=True)
        

    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(f"⚠️ Low confidence ({confidence:.1f}%) — please retake a clearer photo.")
    else:
        # Grad-CAM
        heatmap, _ = make_gradcam_heatmap(img_array_expanded, model, LAST_CONV_LAYER)
        overlay = get_gradcam_overlay(img_array, heatmap)

        with col2:
            st.image(overlay, caption="Model Focus (Grad-CAM)", use_container_width=True)

        st.success(f"### Predicted: **{predicted_label.upper()}** ({confidence:.1f}% confidence)")

        info = waste_info[predicted_label]
        st.write(f"**Recyclable:** {'✅ Yes' if info['recyclable'] else '❌ No'}")
        st.write(f"**Recommended Bin:** {info['bin']}")
        st.info(f"💡 Tip: {info['tip']}")
        # Add to history
        st.session_state.history.append({
            "label": predicted_label,
            "confidence": f"{confidence:.1f}%"
        })
else:
    st.info("👆 Upload an image to get started.")
    # Show history sidebar
if st.session_state.history:
    st.sidebar.header("📋 Session History")
    for i, entry in enumerate(reversed(st.session_state.history), 1):
        st.sidebar.write(f"{i}. {entry['label'].capitalize()} — {entry['confidence']}")
