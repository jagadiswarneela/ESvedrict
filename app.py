import gradio as gr
import numpy as np
import librosa
import tensorflow_hub as hub
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from pathlib import Path
import os

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data" / "processed" / "yamnet_features.npy"
LABELS_PATH = ROOT / "data" / "processed" / "yamnet_labels.npy"
META_PATH = ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"
HISTORY_PATH = ROOT / "classification_history.csv"

# VLC-inspired Custom CSS with Tab styling
vlc_css = """
body, .gradio-container {
    background-color: #2b2b2b !important;
    color: #ffffff !important;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.block {
    background-color: #1e1e1e !important;
    border: 1px solid #444444 !important;
    border-radius: 4px !important;
}
.primary {
    background-color: #ff8800 !important;
    color: white !important;
    border: none !important;
    font-weight: bold !important;
    font-size: 1.1em !important;
}
.primary:hover {
    background-color: #e67a00 !important;
}
.secondary, .stop {
    background-color: #444444 !important;
    color: white !important;
}
.tab-nav button {
    background-color: #2b2b2b !important;
    color: #aaaaaa !important;
    border: none !important;
    font-size: 16px !important;
    padding: 10px 20px !important;
}
.tab-nav button.selected {
    background-color: #1e1e1e !important;
    color: #ff8800 !important;
    border-bottom: 3px solid #ff8800 !important;
    font-weight: bold !important;
}
footer {
    display: none !important;
}
"""

print("Loading data and training model...")
X = np.load(FEATURES_PATH)
y = np.load(LABELS_PATH)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = LogisticRegression(max_iter=5000)
model.fit(X_scaled, y)

yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
meta = pd.read_csv(META_PATH)
class_names = sorted(meta['category'].unique())

# LOAD PREVIOUS HISTORY FROM CSV
if HISTORY_PATH.exists():
    session_history = pd.read_csv(HISTORY_PATH).to_dict('records')
    print(f"Loaded {len(session_history)} previous history entries.")
else:
    session_history = []

print("Model ready! Launching interface...")

def predict_sound(audio_file):
    global session_history
    
    if audio_file is None:
        return "Please upload or record an audio file.", {"Unknown": 1.0}, pd.DataFrame(session_history), str(HISTORY_PATH) if HISTORY_PATH.exists() else None
    
    try:
        waveform, sr = librosa.load(audio_file, sr=16000, mono=True)
        _, embeddings, _ = yamnet(waveform.astype(np.float32))
        embedding = np.mean(embeddings.numpy(), axis=0, keepdims=True)
        embedding_scaled = scaler.transform(embedding)
        prediction = model.predict(embedding_scaled)[0]
        probabilities = model.predict_proba(embedding_scaled)[0]
        
        top_indices = np.argsort(probabilities)[::-1][:5]
        top_probs = {class_names[idx]: float(probabilities[idx]) for idx in top_indices}
        confidence = float(max(probabilities))
        result_text = f"Predicted: {prediction.upper()} ({confidence:.2%} confidence)"
        
        timestamp = pd.Timestamp.now().strftime("%H:%M:%S")
        filename = Path(audio_file).name
        session_history.append({
            "Time": timestamp,
            "File": filename,
            "Prediction": prediction,
            "Confidence": f"{confidence:.2%}"
        })
        
        hist_df = pd.DataFrame(session_history)
        hist_df.to_csv(HISTORY_PATH, index=False)
        
        return result_text, top_probs, hist_df, str(HISTORY_PATH)
        
    except Exception as e:
        print(f"Error occurred: {e}")
        return f"Error processing audio: {str(e)}", {"Error": 1.0}, pd.DataFrame(session_history), str(HISTORY_PATH) if HISTORY_PATH.exists() else None

# Build the Blocks layout
with gr.Blocks(css=vlc_css, theme=gr.themes.Default(), title="ESvedrict") as demo:
    
    gr.HTML("""
    <div style="text-align: center; margin-bottom: 30px; padding: 10px;">
        <h1 style="color: #ff8800; font-size: 3.5em; margin: 0; font-weight: bold;">🎵 ESvedrict</h1>
        <p style="color: #aaaaaa; font-size: 1.2em; margin-top: 5px;">Environmental Sound Classification System</p>
    </div>
    """)
    
    with gr.Tabs():
        with gr.TabItem(" Classify"):
            with gr.Row():
                with gr.Column():
                    audio_input = gr.Audio(type="filepath", sources=["upload", "microphone"], label="Upload or Record Environmental Sound")
                    submit_btn = gr.Button("Classify Sound", variant="primary")
                with gr.Column():
                    result_text = gr.Textbox(label="Prediction Result", interactive=False)
                    top_probs = gr.Label(label="Top 5 Probabilities")
                    
        with gr.TabItem(" History"):
            gr.Markdown("### Previous Classifications")
            # Initialize with existing history
            history_df = gr.Dataframe(
                label="Session History", 
                value=pd.DataFrame(session_history),
                headers=["Time", "File", "Prediction", "Confidence"], 
                interactive=False
            )
            download_file = gr.File(label="Download History (CSV)", value=str(HISTORY_PATH) if HISTORY_PATH.exists() else None)
            
        with gr.TabItem(" Application Details"):
            gr.Markdown("""
            ###  Project Overview
            This application demonstrates a machine learning pipeline for Environmental Sound Classification (ESC). 
            The core objective was to compare traditional audio feature extraction against modern deep learning transfer learning.
            
            ### Experimental Results (ESC-50 Dataset)
            We tested both approaches using a rigorous 5-fold cross-validation on 2,000 audio recordings:
            
            *   **Traditional Approach (MFCC + Random Forest):** 50.60% Accuracy
            *   **Modern Approach (Pretrained YAMNet + Logistic Regression):** 85.30% Accuracy
            *   **Performance Improvement:** +34.70 percentage points
            
            ### How it Works
            1. The uploaded or recorded audio is converted to mono 16kHz WAV.
            2. It is passed through **YAMNet**, a deep neural network pretrained on millions of audio clips (AudioSet).
            3. YAMNet extracts a 1,024-dimensional embedding (a mathematical fingerprint of the sound).
            4. A **Logistic Regression** classifier, trained on the ESC-50 dataset, predicts the sound category based on this fingerprint.
            
            ---
            
            ### The Limitations (Being Honest & Scientific)
            *   **Class Limit:** The model can only recognize the 50 specific sounds it was trained on. If you play a sound outside those 50 classes, it will force it into the closest match.
            *   **Audio Quality Sensitivity:** As we found in our external testing, if a recording has too much background noise, silence, or overlapping sounds (like a train recording that also has birds and car horns), the model's confidence drops.
            *   **Compute Power:** Running the deep-learning YAMNet model requires more processing power than the simple, lightweight MFCC method.
            """)

    submit_btn.click(
        fn=predict_sound,
        inputs=audio_input,
        outputs=[result_text, top_probs, history_df, download_file]
    )

if __name__ == "__main__":
    demo.launch()