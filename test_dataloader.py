"""测试数据加载器是否正常工作"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from lib.datasets.dataset import WebFace_LMDB
from easydict import EasyDict
import time

# 创建简单的配置
config = EasyDict()
config.DATASET = EasyDict()
config.DATASET.LMDB_FILE = "data/datasets/CASIA-112x96-LMDB.lmdb"
config.DATASET.ROOT = "data/datasets/"
config.TRAIN = EasyDict()
config.TRAIN.MODE = "Clean"
config.TRAIN.PATTERN = 4

# 简单的transform
from torchvision import transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

print("Creating dataset...")
try:
    dataset = WebFace_LMDB(
        config.DATASET.LMDB_FILE,
        mode=config.TRAIN.MODE,
        img_size=(112, 96),
        pattern=config.TRAIN.PATTERN,
        transform=transform,
        ratio=4
    )
    print(f"Dataset created! Length: {len(dataset)}")
except Exception as e:
    print(f"Error creating dataset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nCreating DataLoader...")
dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=4,  # 很小的batch size用于测试
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

print("Testing data loading...")
start_time = time.time()
try:
    for i, data in enumerate(dataloader):
        img, label, mask_label, imgPaths = data
        elapsed = time.time() - start_time
        print(f"Batch {i+1} loaded successfully!")
        print(f"  Image shape: {img.shape}")
        print(f"  Label shape: {label.shape}")
        print(f"  Time: {elapsed:.2f}s")
        
        if i >= 2:  # 只测试前3个batch
            break
    print("\n✅ DataLoader is working correctly!")
except Exception as e:
    print(f"\n❌ Error loading data: {e}")
    import traceback
    traceback.print_exc()

