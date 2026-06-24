import numpy as np
import torch
import os
import glob
from PIL import Image
import cv2 as cv
import re
from torch.utils.data import Dataset

class LUADTrainingDataset(Dataset):
    CLASSES = ["TE", "NEC", "LYM", "TAS"] # Tumor epithelial, Necrosis, Lymphocyte, Tumor-associated stroma
    def __init__(self, img_root="/project/hnguyen2/mvu9/datasets/LUAD-HistoSeg/training", transform=None):
        super(LUADTrainingDataset, self).__init__()
        self.img_root = img_root
        self.transform = transform
        self.get_images_and_labels(img_root)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        cls_label = self.cls_labels[index]
        assert os.path.exists(img_path), "img_path: {} does not exists".format(img_path)

        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
        if img is None:
            img = np.array(Image.open(img_path).convert('RGB'))
        else:
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

        if self.transform is not None:
            img = self.transform(image=img)["image"]

        return os.path.basename(img_path), img, cls_label, 0

    def get_images_and_labels(self, img_root):
        self.img_paths = sorted(glob.glob(os.path.join(img_root, "*.png")))
        self.cls_labels = []
        
        for img_path in self.img_paths:
            fname = os.path.basename(img_path)
            label_match = re.search(r'\[(.*?)\]', fname)
            if label_match:
                label_str = label_match.group(1).replace(' ', '')
                cls_label = np.array([int(x) for x in label_str])
            else:
                cls_label = np.zeros(4)
            self.cls_labels.append(cls_label)

class LUADTestDataset(Dataset):
    CLASSES = ["TE", "NEC", "LYM", "TAS"]
    def __init__(self, root="/project/hnguyen2/mvu9/datasets/LUAD-HistoSeg", split="test", transform=None):
        assert split in ["test", "val"], "split must be one of [test, val]"
        super(LUADTestDataset, self).__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.get_images_and_labels(root, split)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        mask_path = self.mask_paths[index]
        assert os.path.exists(img_path), "img_path: {} does not exists".format(img_path)
        assert os.path.exists(mask_path), "mask_path: {} does not exists".format(mask_path)

        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
        if img is None:
            img = np.array(Image.open(img_path).convert('RGB'))
        else:
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
            
        mask = np.array(Image.open(mask_path))
        
        unique_labels = np.unique(mask)
        cls_label = np.zeros(4)
        for val in unique_labels:
            # P-mode palette indices: 0=TE, 1=NEC, 2=LYM, 3=TAS, 4=BG
            if 0 <= val <= 3:
                cls_label[val] = 1

        if self.transform is not None:
            transformed = self.transform(image=img, mask=mask)
            img = transformed["image"]
            mask = transformed["mask"]

        return os.path.basename(img_path), img, cls_label, mask

    def get_images_and_labels(self, root, split):
        img_dir = os.path.join(root, split, "img")
        mask_dir = os.path.join(root, split, "mask")
        
        self.img_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        self.mask_paths = []
        for img_path in self.img_paths:
            basename = os.path.basename(img_path)
            self.mask_paths.append(os.path.join(mask_dir, basename))

class LUADWSSSDataset(Dataset):
    CLASSES = ["TE", "NEC", "LYM", "TAS"]
    def __init__(self, root="/project/hnguyen2/mvu9/datasets/LUAD-HistoSeg/training", mask_name="pseudo_label", transform=None):
        super(LUADWSSSDataset, self).__init__()
        self.root = root
        self.mask_name = mask_name
        self.transform = transform
        self.get_images_and_labels(root, mask_name)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        mask_path = self.mask_paths[index]
        cls_label = self.cls_labels[index]
        assert os.path.exists(img_path), "image path: {}, does not exist".format(img_path)
        assert os.path.exists(mask_path), "mask path: {}, does not exist".format(mask_path)

        img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
        if img is None:
            img = np.array(Image.open(img_path).convert('RGB'))
        else:
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
            
        mask = np.array(Image.open(mask_path))
        if self.transform is not None:
            transformed = self.transform(image=img, mask=mask)
            img = transformed["image"]
            mask = transformed["mask"]

        return os.path.basename(img_path), img, cls_label, mask

    def get_images_and_labels(self, root, mask_name):
        self.img_paths = sorted(glob.glob(os.path.join(root, "img", "*.png")))
        self.mask_paths = []
        self.cls_labels = []

        for img_path in self.img_paths:
            img_name = os.path.basename(img_path)
            self.mask_paths.append(os.path.join(root, mask_name, img_name))
            
            label_match = re.search(r'\[(.*?)\]', img_name)
            if label_match:
                label_str = label_match.group(1).replace(' ', '')
                cls_label = np.array([int(x) for x in label_str])
            else:
                cls_label = np.zeros(4)
            self.cls_labels.append(cls_label)


