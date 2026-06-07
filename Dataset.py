import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
from pathlib import Path
import random
import json

from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt


class SegmentationDataset(Dataset):
    def __init__(self, dataset_root, subset_name, image_size=(256, 256),
                 augment=False, num_fg_classes=2):
        self.dataset_root = Path(dataset_root)
        self.subset_name = subset_name
        self.image_size = image_size
        self.augment = augment
        self.num_fg_classes = num_fg_classes   # catheter=1, guidewire=2 

        # Build paths
        self.subset_path = self.dataset_root / "segmentation" / subset_name
        self.images_path = self.subset_path / "images"
        self.masks_path = self.subset_path / "masks"
        self.topo_path = self.subset_path / "topo_gt"   # new folder for cached GT

        self.topo_path.mkdir(exist_ok=True)

        # Get image paths
        self.image_files = sorted(list(self.images_path.glob("*.png")))
        if not self.image_files:
            raise ValueError(f"No PNG images found in {self.images_path}")

        print(f"Found {len(self.image_files)} images in {subset_name}")

        # Pre-generate any missing topology GT files (runs once, then cached)
        self._precompute_topo_gt()

        # Base transforms
        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize(image_size, interpolation=Image.BILINEAR)
        self.resize_mask = transforms.Resize(image_size, interpolation=Image.NEAREST)


    def _load_image_and_mask(self, image_path: Path):
        img = Image.open(image_path).convert("L")
        img = self.resize(img)
        img = self.to_tensor(img)

        mask_path = self.masks_path / f"{image_path.stem}.npy"
        mask = np.load(mask_path)
        mask = torch.tensor(mask, dtype=torch.long)
        mask = F.interpolate(mask.unsqueeze(0).unsqueeze(0).float(),
                                  size=self.image_size, mode="nearest"
                                  ).squeeze(0).squeeze(0).long()
        return img, mask
    

    # topology GT generation 
    def _topo_paths(self, stem: str):
        return (self.topo_path / f"{stem}_skel.npy",
                self.topo_path / f"{stem}_dist.npy")
    

    def _make_topo_gt(self, mask: np.ndarray):
        H, W = mask.shape
        skel = np.zeros((self.num_fg_classes, H, W), dtype=np.float32)
        dist = np.zeros((self.num_fg_classes, H, W), dtype=np.float32)

        for i, cls in enumerate(range(1, self.num_fg_classes + 1)):
            binary = (mask == cls).astype(np.uint8)

            if binary.sum() == 0:   # class absent in this mask — leave as zeros
                continue

            skel[i] = skeletonize(binary).astype(np.float32)

            dt = distance_transform_edt(binary).astype(np.float32)
            dist[i] = dt / (dt.max() + 1e-6)   # normalise to [0, 1]

        return skel, dist
    

    def _precompute_topo_gt(self):
        missing = [p for p in self.image_files if not self._topo_paths(p.stem)[0].exists()]

        if not missing:
            print(f"  [{self.subset_name}] Topology GT already cached ({len(self.image_files)} files)")
            return

        print(f"[{self.subset_name}] Generating topology GT for {len(missing)} masks (one-time, please wait)...")

        for image_path in missing:
            mask_path = self.masks_path / f"{image_path.stem}.npy"
            mask = np.load(mask_path)

            skel, dist = self._make_topo_gt(mask)

            skel_path, dist_path = self._topo_paths(image_path.stem)
            np.save(skel_path, skel)
            np.save(dist_path, dist)

        print(f"[{self.subset_name}] Topology GT saved to {self.topo_path}")


    def _load_topo_gt(self, stem: str):
        skel_path, dist_path = self._topo_paths(stem)
        skel = torch.tensor(np.load(skel_path), dtype=torch.float32)
        dist = torch.tensor(np.load(dist_path), dtype=torch.float32)

        # Resize to training resolution if the raw mask differs
        if skel.shape[-2:] != torch.Size(self.image_size):
            skel = F.interpolate(skel.unsqueeze(0), size=self.image_size,
                                 mode="nearest").squeeze(0)
            dist = F.interpolate(dist.unsqueeze(0), size=self.image_size,
                                 mode="bilinear", align_corners=False).squeeze(0)
        return skel, dist


    # augmentation
    def _augment(self, img, mask, skel, dist):
        # Horizontal flip
        if random.random() < 0.5:
            img = torch.flip(img,  dims=[2])
            mask = torch.flip(mask, dims=[1])
            skel = torch.flip(skel, dims=[2])
            dist = torch.flip(dist, dims=[2])

        # Vertical flip
        if random.random() < 0.5:
            img = torch.flip(img,  dims=[1])
            mask = torch.flip(mask, dims=[0])
            skel = torch.flip(skel, dims=[1])
            dist = torch.flip(dist, dims=[1])

        # Brightness
        if random.random() < 0.5:
            delta = (random.random() - 0.5) * 0.4
            img = torch.clamp(img + delta, 0, 1)

        # Contrast
        if random.random() < 0.5:
            factor = 0.75 + random.random() * 0.5
            mean = img.mean()
            img = torch.clamp((img - mean) * factor + mean, 0, 1)

        # Gaussian noise
        if random.random() < 0.5:
            img = torch.clamp(img + torch.randn_like(img) * 0.02, 0, 1)

        # Rotation — applied consistently to all maps
        if random.random() < 0.5:
            angle = random.uniform(-30, 30)
            img = TF.rotate(img,  angle, interpolation=transforms.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask.unsqueeze(0), angle,
                              interpolation=transforms.InterpolationMode.NEAREST).squeeze(0)
            skel= TF.rotate(skel, angle,
                              interpolation=transforms.InterpolationMode.NEAREST)
            dist = TF.rotate(dist, angle,
                              interpolation=transforms.InterpolationMode.BILINEAR)

        return img, mask, skel, dist


    def __getitem__(self, idx):
        path = self.image_files[idx]
        img, mask = self._load_image_and_mask(path)
        skel, dist = self._load_topo_gt(path.stem)

        if self.augment:
            img, mask, skel, dist = self._augment(img, mask, skel, dist)

        return img, mask, skel, dist
    
    
    def __len__(self): 
        return len(self.image_files)
    

def compute_combined_counts(datasets, num_classes=3):
    counts = torch.zeros(num_classes)

    for dataset in datasets:
        cache_file = dataset.subset_path / "class_weights_raw_counts.json"

        if cache_file.exists():
            with open(cache_file, 'r') as f:
                dataset_counts = torch.tensor(json.load(f))
            print(f"[{dataset.subset_name}] Loaded cached counts")
        else:
            print(f"  [{dataset.subset_name}] Counting pixels (one-time)...")
            dataset_counts = torch.zeros(num_classes)
            for image_path in dataset.image_files:
                mask = torch.tensor(np.load(dataset.masks_path / f"{image_path.stem}.npy"))
                for cls in range(num_classes):
                    dataset_counts[cls] += (mask == cls).sum().item()
            with open(cache_file, 'w') as f:
                json.dump(dataset_counts.tolist(), f)

        counts += dataset_counts

    print(f"\nCombined pixel counts — BG: {counts[0]:.0f} | Catheter: {counts[1]:.0f} | Guidewire: {counts[2]:.0f}")

    return counts


# Loaders
def train_loader(dataset_root, split=0.8, batch_size=32,
                 image_size=(256, 256), num_workers=8, augment=True):
    animal = SegmentationDataset(dataset_root, "animal_train",  image_size, augment)
    phantom = SegmentationDataset(dataset_root, "phantom_train", image_size, augment)

    counts = compute_combined_counts([animal, phantom])
    combined = ConcatDataset([animal, phantom])

    train_size = int(split * len(combined))
    val_size = len(combined) - train_size
    train_set, val_set = random_split(combined, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, counts


def test_loader(dataset_root, batch_size=32, image_size=(256, 256), num_workers=8):
    animal = SegmentationDataset(dataset_root, "animal_test",  image_size, augment=False)
    phantom = SegmentationDataset(dataset_root, "phantom_test", image_size, augment=False)

    combined = ConcatDataset([animal, phantom])
    return DataLoader(combined, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)
    
    
def pixel_count(dataset_root): 
    ani_train = SegmentationDataset(dataset_root, "animal_train", 256, False)
    pha_train = SegmentationDataset(dataset_root, "phantom_train", 256, False)
    ani_test = SegmentationDataset(dataset_root, "animal_test", 256, False)
    pha_test = SegmentationDataset(dataset_root, "phantom_test", 256, False)
    
    count = compute_combined_counts([ani_train, ani_test, pha_test, pha_train])
    print(f"catheter count: {count[1]}")
    print(f"guidewire count: {count[2]}")


if __name__ == "__main__":
    pixel_count("Dataset")