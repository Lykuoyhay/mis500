"""Dataset class, transforms and seeding."""
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from config import IMG

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet statistics

# Augmentation applies to training images only; no horizontal flip (it changes sign meaning).
TF_TRAIN = T.Compose([
    T.Resize((IMG, IMG)),
    T.ColorJitter(0.3, 0.3, 0.3, 0.05),
    T.RandomRotation(10),
    T.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    T.GaussianBlur(3, sigma=(0.1, 1.5)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
TF_EVAL = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])


class SignDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = list(paths), list(labels), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
