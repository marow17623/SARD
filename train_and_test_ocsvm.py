# EGTR
# Copyright (c) 2024-present NAVER Cloud Corp.
# Apache-2.0

from argparse import ArgumentParser
import json
from glob import glob
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import cv2, os
from PIL import Image
import numpy as np

import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.svm import OneClassSVM
import pickle, random
from pathlib import Path

num_random_normal = 10

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# extract feature
class ResNetFeatureExtractor(torch.nn.Module):
    def __init__(self):
        super(ResNetFeatureExtractor, self).__init__()
        self.resnet = models.resnet50(pretrained=True)
        self.resnet = torch.nn.Sequential(*list(self.resnet.children())[:-1])

    def forward(self, x):
        with torch.no_grad():
            features = self.resnet(x)
        return features.view(features.size(0), -1)

class IndoorDataset(Dataset):
    def __init__(self, data_path, mode='train', transform=None):
        """
        :param data_path: dataset path
        :param transform: image transformation
        """
        # 篩選符合條件的圖像路徑
        if isinstance(data_path, list):
            self.img_paths = sorted(data_path)
        elif mode == 'train':
            self.img_paths = [os.path.join(data_path, img_path) for img_path in os.listdir(data_path) if '0#' in img_path]
            self.img_paths = sorted(self.img_paths)[::2]
        elif mode == 'test':
            self.img_paths = [os.path.join(data_path, img_path) for img_path in os.listdir(data_path) if '0#' in img_path]
            self.img_paths = sorted(self.img_paths)[1::2]
            self.img_paths += [os.path.join(data_path, img_path) for img_path in os.listdir(data_path) if '1#' in img_path]
        self.transform = transform

    def __len__(self):
        """
        :return: dataset size
        """
        return len(self.img_paths)

    def __getitem__(self, idx):
        """
        :param idx: index of image
        :return: image and index
        """
        img_path = self.img_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = int(os.path.basename(img_path).split('#')[0])

        if self.transform:
            image = self.transform(image)

        return image, idx 
    
    def get_img_path(self, idx):
        return self.img_paths[idx]

def INDOOR(data_path, mode='train', shuffle=True, num_workers=1, img_size=(112,160)):
	num_channels = 3
	transform = transforms.Compose([
		transforms.Resize(img_size),
		transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
		])
	dataset = IndoorDataset(data_path, mode=mode, transform=transform)

	return torch.utils.data.DataLoader(dataset, shuffle=shuffle, batch_size=1, num_workers=num_workers)
    
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--svm_name", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="/mnt/home/yuchen-l")
    parser.add_argument("--threshold", help="anomaly threshold", type=float, default=0.2)
    args = parser.parse_args()

    img_size = (800,1066)

    svm_save_path = os.path.join(args.output_dir, 'ocsvm', f'ocsvm_{args.svm_name}.pkl')
    svm_save_path = Path(svm_save_path)

    # load ResNet
    feature_extractor = ResNetFeatureExtractor()
    feature_extractor.eval()
    feature_extractor.cuda()

    data_split_log_path = os.path.join(args.data_path,
        f"target_imgset_log{num_random_normal}_all.json")

    if os.path.exists(data_split_log_path):
        with open(data_split_log_path, 'r') as f:
            data_split_log = json.load(f)

    acc_list = []
    for set_idx, (img_set_name, target_img_names) in enumerate(data_split_log.items(),1):
        target_img_paths = [os.path.join(args.data_path,name+".jpg") for name in target_img_names]
        print(f"{img_set_name} ({set_idx})")

        # load dataset
        dataloader = INDOOR(target_img_paths, mode='train', shuffle=True, num_workers=0, img_size=img_size)

        # get one-class SVM
        model = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)

        # === training stage ===
        # extract features from images
        features_list = []
        for images, idx in tqdm(dataloader):
            images = images.cuda()
            with torch.no_grad():
                features = feature_extractor(images).cpu().numpy()
            features_list.append(features)
        features_array = np.vstack(features_list)

        # train one-class SVN
        model.fit(features_array)
    
        # === testing stage ===
        ImgAnoScoreDict = dict()

        for image, idx in tqdm(dataloader):
            image = image.cuda()
            image_path = dataloader.dataset.get_img_path(idx)

            with torch.no_grad():
                features = feature_extractor(image).cpu().numpy()

            anomaly_score = -model.decision_function(features)[0]
            ImgAnoScoreDict[Path(image_path).stem] = anomaly_score

        max_img_name, max_score = max(ImgAnoScoreDict.items(), key=lambda x: x[1])
        acc = int("1#" in max_img_name)
        acc_list.append(acc)

    # get score
    img_acc = np.sum(acc_list)/len(acc_list)
    print(f"num_random_normal = {num_random_normal}")
    print(f"Img Acc: {img_acc}")
