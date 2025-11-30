# app/streamlit_app.py
import streamlit as st
from pathlib import Path
from src.combined.inference_pipeline import analyze_video
import tempfile

st.title("Multimodal Women Safety Demo")
st.markdown("Upload a short video. The system will analyze audio (screams) and video for potential violence (prototype).")

uploaded_file = st.file_uploader("Upload MP4 video", type=["mp4","mov","avi"])
if uploaded_file:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    tfile.flush()
    st.video(tfile.name)
    st.write("Analyzing (this may take 10-40s on CPU)...")
    result = analyze_video(tfile.name)
    st.write("Audio scream probability:", result['audio_prob'])
    st.write("Video violence flag (heuristic):", result['video_flag'])
    if result['alert']:
        st.error("ALERT — Possible harassment/violence detected.")
    else:
        st.success("No immediate danger detected (prototype).")
