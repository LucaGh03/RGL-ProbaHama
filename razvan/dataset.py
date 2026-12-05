import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomRotate90:
    """Apply a uniformly random 0/90/180/270-degree rotation to an image tensor."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        k = int(torch.randint(0, 4, (1,)).item())
        return torch.rot90(x, k=k, dims=(-2, -1)) if k > 0 else x


class BloodMNISTDataset(Dataset):
    """Dataset for BloodMNIST uint8 RGB images with bicubic upsampling and D4 augs."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray | None = None,
        img_size: int = 224,
        is_train: bool = False,
    ) -> None:
        self.images = images
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64).reshape(-1)

        if is_train:
            ops: list[object] = [
                v2.ToImage(),
                v2.RandomResizedCrop(
                    (img_size, img_size),
                    scale=(0.88, 1.0),
                    ratio=(0.92, 1.08),
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomVerticalFlip(p=0.5),
                RandomRotate90(),
                v2.ToDtype(torch.float32, scale=True),
                v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        else:
            ops = [
                v2.ToImage(),
                v2.Resize(
                    (img_size, img_size),
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        self.transform = v2.Compose(ops)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
            img = np.transpose(img, (1, 2, 0))
        img_t = self.transform(img)
        if self.labels is not None:
            return img_t, torch.tensor(self.labels[idx], dtype=torch.long)
        return img_t


def predict_with_tta(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Average softmax probabilities across all 8 D4 dihedral orientations."""
    model.eval()
    use_amp = device.type == "cuda"
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            images = batch[0] if isinstance(batch, (tuple, list)) else batch
            images = images.to(device, non_blocking=use_amp)

            probs_sum: torch.Tensor | None = None
            for flip in (False, True):
                base = torch.flip(images, dims=(-1,)) if flip else images
                for k in range(4):
                    x_aug = torch.rot90(base, k=k, dims=(-2, -1)) if k > 0 else base
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(x_aug)
                    probs = torch.softmax(logits.float(), dim=-1)
                    probs_sum = probs if probs_sum is None else probs_sum + probs

            all_probs.append((probs_sum / 8.0).cpu().numpy().astype(np.float32))

    return np.concatenate(all_probs, axis=0)
