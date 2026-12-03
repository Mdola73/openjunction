"""PyTorch dataset over extracted frames (frames/<split>/<label>/<clip>_<k>.jpg)."""
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from .. import CLASSES

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics


def make_transform(train: bool, augment: bool, size: int = 224):
    ops = [T.Resize((size, size))]
    if train and augment:
        # realistic changes only: a mirrored road, slight framing and lighting shifts
        ops = [T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
               T.RandomHorizontalFlip(),
               T.ColorJitter(brightness=0.2, contrast=0.2)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(MEAN, STD)])


class FrameDataset(Dataset):
    def __init__(self, root, split, clip_ids=None, transform=None):
        self.items = []
        for li, label in enumerate(CLASSES):
            d = os.path.join(root, split, label)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                clip = fn.rsplit("_", 1)[0]
                if clip_ids is None or clip in clip_ids:
                    self.items.append((os.path.join(d, fn), li, clip))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y, clip = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), y, clip

    def class_weights(self):
        counts = torch.bincount(torch.tensor([y for _, y, _ in self.items]), minlength=len(CLASSES)).float()
        return (counts.sum() / (len(CLASSES) * counts.clamp(min=1)))
