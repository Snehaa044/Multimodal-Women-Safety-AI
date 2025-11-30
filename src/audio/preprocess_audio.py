# src/audio/preprocess_audio.py
import os
import librosa
import numpy as np
from pathlib import Path
from src.utils import ensure_dir

SR = 16000
N_MFCC = 40

def extract_mfcc(audio_path, sr=SR, n_mfcc=N_MFCC, duration=4.0):
    y, _ = librosa.load(audio_path, sr=sr, duration=duration)
    if len(y) < int(sr*duration):
        y = np.pad(y, (0, max(0, int(sr*duration)-len(y))))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # mean + std to fixed size vector
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_std = mfcc.std(axis=1)
    feat = np.concatenate([mfcc_mean, mfcc_std])
    return feat

def preprocess_folder(input_dir, out_file):
    input_dir = Path(input_dir)
    ensure_dir(Path(out_file).parent)
    rows = []
    for p in input_dir.rglob('*.wav'):
        try:
            feat = extract_mfcc(str(p))
            label = 1 if 'scream' in str(p).lower() or 'violence' in str(p).lower() else 0
            rows.append((str(p), feat.tolist(), int(label)))
        except Exception as e:
            print("error", p, e)
    import json
    with open(out_file, 'w') as f:
        json.dump(rows, f)
    print(f"Saved features to {out_file}")
