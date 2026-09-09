# ♻️ EcoSort AI

Ever held a chip packet over a bin wondering if it's plastic or just trash? Yeah, me too — that's why I built this.

**EcoSort AI** classifies a photo of a waste item into cardboard, glass, metal, paper, plastic, or trash, and tells you if it's recyclable, which bin it goes in, and a quick disposal tip.

🔗 **Try it live:** [ecosortai-4tdys9t3eqftyr3tx8bb6y.streamlit.app](https://ecosortai-4tdys9t3eqftyr3tx8bb6y.streamlit.app)
> Free-tier hosting — give it a minute to wake up if it's been idle.

## Under the hood

Trained and compared **MobileNetV2** vs **EfficientNetB0** via transfer learning — EfficientNetB0 won with **88% accuracy**. Fixed a class imbalance issue (too few "trash" images) using weighted training, added **Grad-CAM** so predictions aren't a black box, and built in a confidence threshold so it asks for a clearer photo instead of guessing wrong.

## Built with

`Python` · `TensorFlow/Keras` · `MobileNetV2` · `EfficientNetB0` · `OpenCV` · `Streamlit` · `Google Colab`

## Performance

| Model | Accuracy |
|---|---|
| MobileNetV2 | 84% |
| **EfficientNetB0** | **88%** |
