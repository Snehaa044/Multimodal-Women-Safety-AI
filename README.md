# multimodal-women-safety-ai

Prototype multimodal (audio + video) system for detecting possible harassment/violence in short clips.

## Quick start (prototype)
1. Set up venv and install requirements: `pip install -r requirements.txt`
2. Download sample datasets into `data/video_raw` and `data/audio_raw` (see links in project README).
3. Preprocess audio:
   `python src/audio/preprocess_audio.py --input data/audio_raw --out data/processed/audio_features.json`
4. Train a small audio model:
   `python src/audio/train_audio.py --features data/processed/audio_features.json --out models/audio_model.pt --epochs 6`
5. Run Streamlit demo:
   `streamlit run app/streamlit_app.py`

**Note**: This is a prototype. For production you must train a video model on RWF-2000 and combine predictions with a proper fusion model.
