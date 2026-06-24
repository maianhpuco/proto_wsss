import numpy as np
from numpy.lib.utils import deprecate
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import os
import glob
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2 as cv
import re
import random


class BCSSTrainingDataset(Dataset):
    CLASSES = ["TUM", "STR", "LYM", "NEC", "BACK"]
    def __init__(self, img_root="../data/BCSS-WSSS/train", transform=None):
        super(BCSSTrainingDataset, self).__init__()
        self.get_images_and_labels(img_root)
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        cls_label = self.cls_labels[index]
        assert os.path.exists(img_path), "img_path: {} does not exists".format(img_path)

        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)

        if self.transform is not None:
            img = self.transform(image=img)["image"]

        return os.path.basename(img_path), img, cls_label, 0

    def get_images_and_labels(self, img_root=None):
        self.img_paths = []
        self.cls_labels = []

        self.img_paths = glob.glob(os.path.join(img_root, "*.png"))
        for img_path in self.img_paths:
            term_split = re.split("\[|\]", img_path)
            cls_label = np.array([int(x) for x in term_split[1]])
            self.cls_labels.append(cls_label)


class BCSSTestDataset(Dataset):
    CLASSES = ["TUM", "STR", "LYM", "NEC", "BACK"]
    def __init__(self, img_root="../data/BCSS-WSSS/", split="test", transform=None):
        assert split in ["test", "valid"], "split must be one of [test, valid]"
        super(BCSSTestDataset, self).__init__()
        self.get_images_and_labels(img_root, split)
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        mask_path = self.mask_paths[index]
        assert os.path.exists(img_path), "img_path: {} does not exists".format(img_path)
        assert os.path.exists(mask_path), "mask_path: {} does not exists".format(mask_path)

        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
        mask = np.array(Image.open(mask_path))
        cls_label = np.array([0, 0, 0, 0])
        x = np.unique(mask) if np.unique(mask)[-1] != 4 else np.unique(mask)[:-1]
        cls_label[x] = 1

        if self.transform is not None:
            transformed = self.transform(image=img, mask=mask)
            img = transformed["image"]
            mask = transformed["mask"]

        return os.path.basename(img_path), img, cls_label, mask

    def get_images_and_labels(self, img_root=None, split=None):
        self.img_paths = []
        self.mask_paths = []

        self.mask_paths = glob.glob(os.path.join(img_root, split, "mask", "*.png"))

        for mask_path in self.mask_paths:
            img_name = os.path.basename(mask_path)
            self.img_paths.append(os.path.join(img_root, split, "img", img_name))


class BCSSWSSSDataset(Dataset):
    CLASSES = ["TUM", "STR", "LYM", "NEC", "BACK"]
    def __init__(self, img_root="../data/BCSS-WSSS/train", mask_name="pseudo_label", transform=None):
        super(BCSSWSSSDataset, self).__init__()
        self.get_images_and_labels(img_root, mask_name)
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        mask_path = self.mask_paths[index]
        cls_label = self.cls_labels[index]
        assert os.path.exists(img_path), "image path: {}, does not exist".format(img_path)
        assert os.path.exists(mask_path), "mask path: {}, does not exist".format(mask_path)

        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
        mask = np.array(Image.open(mask_path))
        if self.transform is not None:
            transformed = self.transform(image=img, mask=mask)
            img = transformed["image"]
            mask = transformed["mask"]

        return os.path.basename(img_path), img, cls_label, mask

    def get_images_and_labels(self, img_root, mask_name):
        self.img_paths = []
        self.mask_paths = []
        self.cls_labels = []

        self.img_paths = glob.glob(os.path.join(img_root, "img", "*.png"))

        for img_path in self.img_paths:
            img_name = os.path.basename(img_path)
            self.mask_paths.append(os.path.join(img_root, mask_name, img_name))
            term_split = re.split("\[|\]", img_path)
            cls_label = np.array([int(x) for x in term_split[1]])
            self.cls_labels.append(cls_label)


class BCSSGroundingAtomicDataset(Dataset):
    """
    Atomic Visual Grounding Dataset for BCSS-WSSS.
    Each image is paired with ATOMIC queries (one class per query, no compositional).
    Only 4 foreground classes: TUM, STR, LYM, NEC (background ignored).
    
    Training: Uses prompt pool (random rotation)
    Validation/Test: Uses canonical prompts (fixed, reproducible)
    """

    CLASSES = ["TUM", "STR", "LYM", "NEC"]  # Only 4 foreground classes
    
    CANONICAL_PROMPTS = {
        0: "invasive carcinoma",
        1: "fibrous stroma",
        2: "lymphocytic infiltrate",
        3: "tumor necrosis",
    }
    
    TRAINING_PROMPT_POOL = {
        0: [
            "invasive carcinoma",
            "malignant epithelial tumor",
            "tumor epithelium",
            "invasive tumor tissue",
            "solid tumor nests",
            "irregular tumor glands",
            "high-grade carcinoma",
            "malignant glandular structures",
            "tumor cell aggregates",
        ],
        1: [
            "fibrous stroma",
            "tumor-associated stroma",
            "collagen-rich stroma",
            "desmoplastic stroma",
            "fibroblastic tissue",
            "connective tissue stroma",
            "stromal collagen",
            "fibrous connective tissue",
            "desmoplasia",
        ],
        2: [
            "lymphocytic infiltrate",
            "tumor-infiltrating lymphocytes",
            "immune cell infiltrate",
            "dense lymphoid infiltrate",
            "lymphocyte clusters",
            "chronic inflammatory infiltrate",
            "peritumoral lymphocytes",
            "lymphoid aggregates",
            "immune infiltration",
        ],
        3: [
            "tumor necrosis",
            "necrotic tissue",
            "necrotic tumor regions",
            "acellular necrotic debris",
            "geographic necrosis",
            "central tumor necrosis",
            "coagulative necrosis",
            "necrotic areas",
            "dead tumor tissue",
        ],
    }

    def __init__(
        self,
        img_root="../data/BCSS-WSSS/train",
        mask_root=None,
        transform=None,
        is_train=True,
        pos_ratio=0.5,
        seed=42,
    ):
        """
        Args:
            img_root: path to images
            mask_root: path to masks (for valid/test only)
            transform: augmentation pipeline
            is_train: if True, use prompt pool; if False, use canonical prompts
            pos_ratio: fraction of positive samples during training
            seed: random seed
        """
        super().__init__()
        self.img_paths = sorted(glob.glob(os.path.join(img_root, "*.png")))
        self.mask_root = mask_root
        self.transform = transform
        self.is_train = is_train
        self.pos_ratio = pos_ratio

        random.seed(seed)
        np.random.seed(seed)

        # Create atomic (image, query, label) pairs
        # For each image and each class, create both positive and negative samples
        self.pairs = []
        for img_path in self.img_paths:
            presence = self._parse_class_presence(img_path)
            
            # Create one pair per class (4 classes total)
            for class_idx in range(4):  # Only 4 foreground classes
                # Decide if this will be positive or negative
                if presence[class_idx] == 1:
                    # Class is present: always create as positive
                    label = 1.0
                else:
                    # Class is absent: always create as negative
                    label = 0.0
                
                # Sample query from pool or use canonical
                if self.is_train:
                    query = random.choice(self.TRAINING_PROMPT_POOL[class_idx])
                else:
                    query = self.CANONICAL_PROMPTS[class_idx]
                
                self.pairs.append((img_path, query, label, presence))

    def _parse_class_presence(self, img_path):
        """Parse presence vector from filename. Only keep first 4 classes (ignore BACK)."""
        basename = os.path.basename(img_path)
        term_split = re.split(r"\[|\]", basename)
        if len(term_split) < 3:
            return np.zeros(4, dtype=int)
        label_str = term_split[1]
        # Take only first 4 classes, ignore background (5th class)
        return np.array([int(c) for c in label_str[:4]])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, query, label, presence = self.pairs[idx]
        
        # Extract class index from query
        class_idx = self._get_class_idx_from_pair(idx)

        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")

        mask = None
        original_mask_values = None
        # For validation/test, derive label from mask if available
        if self.mask_root is not None and not self.is_train:
            img_name = os.path.basename(img_path)
            mask_path = os.path.join(self.mask_root, img_name)
            if os.path.exists(mask_path):
                mask = np.array(Image.open(mask_path))
                
                # Store original mask unique values before filtering
                original_mask_values = np.unique(mask).tolist()
                
                # Derive binary label from mask presence
                # If mask contains the queried class -> label = 1, else label = 0
                if class_idx in np.unique(mask):
                    label = 1.0
                else:
                    label = 0.0
                
                # Filter mask to keep only the queried class
                # Background is class 4, so don't include it
                filtered_mask = np.zeros_like(mask)
                filtered_mask[mask == class_idx] = 1
                mask = filtered_mask

        if self.transform is not None:
            if mask is not None:
                transformed = self.transform(image=img, mask=mask)
                img = transformed["image"]
                mask = transformed["mask"]
            else:
                transformed = self.transform(image=img)
                img = transformed["image"]

        # Get canonical prompt for this class
        canonical_prompt = self.CANONICAL_PROMPTS[class_idx]

        # Store original mask values as attribute for debugging (validation only)
        result = (
            os.path.basename(img_path),
            img,
            query,
            torch.tensor(label, dtype=torch.float32),
            mask if mask is not None else 0,  # Return 0 if no mask
            class_idx,  # Add class index (0-3)
            canonical_prompt,  # Add canonical prompt for this class
        )
        
        # Attach original mask values as extra info (for validation)
        if original_mask_values is not None:
            result = result + (original_mask_values,)
        
        return result
    
    def _get_class_idx_from_pair(self, idx):
        """Extract class index from pair index."""
        # Each image has 4 pairs (one per class)
        # pair_idx % 4 gives us the class
        return idx % 4


class BCSSGroundingDataset(Dataset):
    """
    Dataset for visual grounding (referring expression) on BCSS-WSSS.
    Each image is paired with multiple natural language queries (multi-label aware).
    """

    CLASSES = ["TUM", "STR", "LYM", "NEC", "BACK"]
    CLASS_NAMES = [
        "invasive tumor",
        "tumor-associated stroma",
        "lymphocytes",
        "necrosis",
        "background / normal tissue",
    ]

    def __init__(
        self,
        img_root="../data/BCSS-WSSS/train",
        transform=None,
        queries_per_image=16,
        pos_ratio=0.65,
        seed=42,
    ):
        super().__init__()
        self.img_paths = sorted(glob.glob(os.path.join(img_root, "*.png")))
        self.transform = transform
        self.queries_per_image = queries_per_image
        self.pos_ratio = pos_ratio

        random.seed(seed)
        np.random.seed(seed)

        self.pairs = []
        for img_path in self.img_paths:
            presence = self._parse_class_presence(img_path)
            for _ in range(queries_per_image):
                query, label = self._sample_query_and_label(presence)
                self.pairs.append((img_path, query, label, presence))

    def _parse_class_presence(self, img_path):
        basename = os.path.basename(img_path)
        term_split = re.split(r"\[|\]", basename)
        if len(term_split) < 3:
            return np.zeros(5, dtype=int)
        label_str = term_split[1]
        return np.array([int(c) for c in label_str])

    def _sample_query_and_label(self, presence: np.ndarray):
        active_indices = np.where(presence == 1)[0].tolist()
        inactive_indices = np.where(presence == 0)[0].tolist()

        is_positive = (len(active_indices) > 0) and (random.random() < self.pos_ratio)

        if is_positive:
            label = 1.0
            if len(active_indices) == 1:
                c = active_indices[0]
                templates = [
                    "the {} region",
                    "the area of {}",
                    "the {} in this histopathology image",
                    "region showing {}",
                    "the {} compartment",
                ]
                query = random.choice(templates).format(self.CLASS_NAMES[c])
            else:
                templates = [
                    "the {} surrounded by {}",
                    "the {} next to the {}",
                    "the {} infiltrating the {}",
                    "{} with {} inside",
                    "the region of {} and {}",
                    "the {} at the interface with {}",
                    "{} containing {}",
                    "the {} adjacent to {}",
                    "the tumor-stroma interface with {}",
                    "the {} and {} regions",
                    "{} infiltrating the {} area",
                ]
                c1 = random.choice(active_indices)
                c2 = random.choice([i for i in active_indices if i != c1])
                query = random.choice(templates).format(
                    self.CLASS_NAMES[c1],
                    self.CLASS_NAMES[c2],
                )
        else:
            label = 0.0
            if inactive_indices:
                c = random.choice(inactive_indices)
                templates_neg = [
                    "the {} region",
                    "the area of {}",
                    "{} surrounded by tumor",
                    "the {} infiltrating the tumor",
                    "the {} inside the invasive carcinoma",
                ]
                query = random.choice(templates_neg).format(self.CLASS_NAMES[c])
            else:
                query = "normal tissue with no pathological features"

        return query, label

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, query, label, presence = self.pairs[idx]

        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")

        if self.transform is not None:
            transformed = self.transform(image=img)
            img = transformed["image"]

        return (
            os.path.basename(img_path),
            img,
            query,
            torch.tensor(label, dtype=torch.float32),
            torch.tensor(presence, dtype=torch.long),
        )
