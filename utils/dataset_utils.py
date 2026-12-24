"""
Dataset Utilities for Otoscopic Disease Recognition
===================================================
Handles directory scanning, stratified train/validation/test dataset splitting,
image transformations, and PyTorch Dataset abstractions.
"""

import os
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Callable
import pandas as pd
import numpy as np
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
except ImportError:
    torch = None
    Dataset = object
    transforms = None

CLASS_NAMES: List[str] = [
    "Acute Otitis Media",
    "Cerumen Impaction",
    "Chronic Otitis Media",
    "Myringosclerosis",
    "Normal"
]

CLASS_TO_IDX: Dict[str, int] = {cls: idx for idx, cls in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {idx: cls for idx, cls in enumerate(CLASS_NAMES)}

# Clinical descriptions for diagnosis presentation
CLASS_DESCRIPTIONS: Dict[str, str] = {
    "Acute Otitis Media": "Acute inflammation of the middle ear with erythematous, bulging tympanic membrane and purulent effusion.",
    "Cerumen Impaction": "Occlusion of the external auditory canal by accumulated cerumen (earwax), obscuring the tympanic membrane.",
    "Chronic Otitis Media": "Persistent or recurrent inflammation with tympanic membrane perforation, discharge, or structural retraction.",
    "Myringosclerosis": "Hyalinization and calcification plaques within the fibrous layer of the tympanic membrane.",
    "Normal": "Healthy, translucent pearly-gray tympanic membrane with crisp light reflex and visible malleus handle."
}


def scan_dataset(root_dir: str = "Datasets/Otoscopic_Data") -> pd.DataFrame:
    """
    Scans the otoscopic data directory and constructs a metadata DataFrame.
    
    Args:
        root_dir: Relative or absolute path to the Otoscopic_Data folder.
        
    Returns:
        pd.DataFrame with columns: [filepath, filename, class_name, label]
    """
    root_path = Path(root_dir)
    records = []
    
    for cls in CLASS_NAMES:
        cls_dir = root_path / cls
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.glob("*.*")):
            if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                records.append({
                    "filepath": str(img_path.resolve()),
                    "filename": img_path.name,
                    "class_name": cls,
                    "label": CLASS_TO_IDX[cls]
                })
                
    df = pd.DataFrame(records)
    return df


def create_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    save_dir: Optional[str] = "Datasets"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataframe into stratified train, validation, and test sets.
    
    WARNING: this splits single files at random. The dataset holds rotated and mirrored copies of
    the same photographs, so copies end up in both training and test sets. Use
    Retraining/01_grouped_split.py and Retraining/06_install.py for a leak-free split.
    
    Args:
        df: Metadata DataFrame with 'label' column.
        train_ratio: Fraction of data for training (default 0.70).
        val_ratio: Fraction of data for validation (default 0.15).
        test_ratio: Fraction of data for testing (default 0.15).
        seed: Random seed for reproducibility.
        save_dir: If provided, saves train_split.csv, val_split.csv, test_split.csv.
        
    Returns:
        (train_df, val_df, test_df)
    """
    from sklearn.model_selection import StratifiedShuffleSplit
    
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Split ratios must sum to 1.0"
    
    # First split: Train vs Temp (Val + Test)
    temp_ratio = val_ratio + test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=temp_ratio, random_state=seed)
    train_idx, temp_idx = next(sss1.split(df, df["label"]))
    
    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    temp_df = df.iloc[temp_idx].copy().reset_index(drop=True)
    
    # Second split: Val vs Test
    test_share_of_temp = test_ratio / temp_ratio
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_share_of_temp, random_state=seed)
    val_idx, test_idx = next(sss2.split(temp_df, temp_df["label"]))
    
    val_df = temp_df.iloc[val_idx].copy().reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].copy().reset_index(drop=True)
    
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    
    if save_dir:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(save_path / "train_split.csv", index=False)
        val_df.to_csv(save_path / "val_split.csv", index=False)
        test_df.to_csv(save_path / "test_split.csv", index=False)
        
    return train_df, val_df, test_df


def get_transforms(img_size: int = 224) -> Dict[str, Callable]:
    """
    Returns image transformation pipelines for training and validation/testing.
    
    Uses standard ImageNet normalization:
      Mean: [0.485, 0.456, 0.406]
      Std:  [0.229, 0.224, 0.225]
    """
    if transforms is None:
        return {}

    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        transforms.ToTensor(),
        norm
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm
    ])
    
    return {
        "train": train_transform,
        "val": val_test_transform,
        "test": val_test_transform
    }


class OtoscopicDataset(Dataset):
    """
    Custom PyTorch Dataset for Otoscopic Disease Recognition.
    """
    def __init__(self, df: pd.DataFrame, transform: Optional[Callable] = None, root_dir: Optional[Path] = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.root_dir = Path(root_dir) if root_dir is not None else None
        
    def __len__(self) -> int:
        return len(self.df)
        
    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        raw_path = str(row["filepath"])
        label = int(row["label"])
        
        # Resolve path
        path_candidate = Path(raw_path)
        if not path_candidate.is_absolute():
            if self.root_dir is not None and (self.root_dir / raw_path).exists():
                path_candidate = self.root_dir / raw_path
            elif path_candidate.exists():
                pass
            elif (Path("..") / raw_path).exists():
                path_candidate = Path("..") / raw_path
            elif (Path(".") / raw_path).exists():
                path_candidate = Path(".") / raw_path
        
        # Load image via PIL
        try:
            image = Image.open(str(path_candidate)).convert("RGB")
        except Exception:
            # Fallback black canvas if unreadable
            image = Image.new("RGB", (224, 224), (0, 0, 0))
            
        if self.transform is not None:
            image = self.transform(image)
            
        return image, label
