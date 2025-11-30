# src/video/train_video.py
# Skeleton script for training a video classifier. This file is intentionally compact.
# Full training requires GPU, data loader for video clips, and more engineering.
import argparse
import torch
import torch.nn as nn
from torchvision.models.video import r3d_18  # small 3D CNN
from src.utils import save_model

def train(video_folder, out='models/vision_model.pt', epochs=5):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = r3d_18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)  # violent vs non-violent
    model = model.to(device)
    # Placeholder: user must implement VideoDataset to load clips
    print("This is a skeleton training script. For full training implement DataLoader for video clips.")
    save_model(model, out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/video_raw')
    parser.add_argument('--out', default='models/vision_model.pt')
    args = parser.parse_args()
    train(args.data, args.out)
