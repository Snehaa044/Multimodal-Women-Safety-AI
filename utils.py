# src/utils.py
import os
import numpy as np
import torch

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_model(model, path):
    torch.save(model.state_dict(), path)

def load_model_state(model, path, device='cpu'):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model
