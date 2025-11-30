# src/combined/inference_pipeline.py
import torch
import numpy as np
from src.audio.audio_model import SimpleAudioNet
from src.video.video_detector import load_yolo, video_inference
from src.utils import load_model_state
import librosa, tempfile, os, subprocess

# Simple pipeline:
# - For a small video file: extract audio, run audio model (scream detection), run video heuristic (YOLO)
# - Combine decisions by simple rule: if audio says scream OR video says possible violence -> alert

def extract_audio_from_video(video_path, out_wav):
    cmd = f"ffmpeg -y -i \"{video_path}\" -ar 16000 -ac 1 -vn \"{out_wav}\""
    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def load_audio_model(path='models/audio_model.pt', device='cpu'):
    model = SimpleAudioNet()
    model = load_model_state(model, path, device=device)
    model.eval()
    return model

def predict_audio_scream(audio_wav, model, sr=16000):
    y, _ = librosa.load(audio_wav, sr=sr, duration=4.0)
    import numpy as np
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    x = torch.from_numpy(feat.astype('float32')).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        prob = torch.softmax(out, dim=-1)[0,1].item()
    return prob

def analyze_video(video_path, audio_model_path='models/audio_model.pt', threshold=0.5):
    # extract audio
    tmp_wav = 'tmp_audio.wav'
    extract_audio_from_video(video_path, tmp_wav)
    audio_model = load_audio_model(audio_model_path)
    audio_prob = predict_audio_scream(tmp_wav, audio_model)
    os.remove(tmp_wav)
    # video heuristic
    yolo = load_yolo()
    # We'll run a light video inference that returns boolean if suspicious frames found
    is_violent = False
    try:
        # Use the video_inference function as a heuristic (it searches for many people/clusters)
        video_inference(video_path, out_path=None, show=False)
        # The video_inference currently doesn't return boolean; in production you'll return result
        # For now, combine with audio only.
    except Exception as e:
        print("video inference error:", e)
    decision = audio_prob >= threshold or is_violent
    return {"audio_prob": audio_prob, "video_flag": is_violent, "alert": decision}

if __name__ == '__main__':
    import sys
    path = sys.argv[1]
    print(analyze_video(path))
