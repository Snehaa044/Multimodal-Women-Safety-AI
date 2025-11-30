# src/audio/train_audio.py
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from src.audio.audio_model import SimpleAudioNet
from src.utils import save_model
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

def load_features(json_file):
    with open(json_file,'r') as f:
        rows = json.load(f)
    X = np.array([r[1] for r in rows], dtype=np.float32)
    y = np.array([r[2] for r in rows], dtype=np.int64)
    return X, y

def train(json_file, out_path='models/audio_model.pt', epochs=10, batch_size=32, lr=1e-3):
    X, y = load_features(json_file)
    X_train, X_val, y_train, y_val = train_test_split(X,y,test_size=0.15,random_state=42)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)), batch_size=batch_size)

    model = SimpleAudioNet(in_dim=X.shape[1])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss=0
        for xb,yb in train_loader:
            preds = model(xb)
            loss = criterion(preds, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        # val
        model.eval()
        correct=0; total=0
        with torch.no_grad():
            for xb,yb in val_loader:
                preds = model(xb)
                correct += (preds.argmax(-1) == yb).sum().item()
                total += yb.size(0)
        acc = correct/total if total>0 else 0
        print(f"Epoch {epoch+1}/{epochs} - loss {total_loss:.4f} - val_acc {acc:.4f}")
    save_model(model, out_path)
    print("Saved audio model to", out_path)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', default='data/processed/audio_features.json')
    parser.add_argument('--out', default='models/audio_model.pt')
    parser.add_argument('--epochs', type=int, default=6)
    args = parser.parse_args()
    train(args.features, args.out, epochs=args.epochs)
