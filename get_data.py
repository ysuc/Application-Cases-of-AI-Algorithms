#get_data

import os
import os.path as osp
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
import torch.nn.functional as F
import cv2
import pathlib

class ImgPair(Dataset):   #获取数据文件列表
    '''构建低分与高分图像对，通过数据加载器加载数据集'''
    def __init__(self, root,datalist,img_size):
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        lr_root = osp.join(root,datalist[0])
        hr_root = osp.join(root,datalist[1])
        lrdata_root = pathlib.Path(lr_root)
        hrdata_root = pathlib.Path(hr_root)
        all_lrimage_paths = list(lrdata_root.glob('*'))
        all_hrimage_paths = list(hrdata_root.glob('*'))
        self.all_lrimage_paths = [str(path) for path in all_lrimage_paths]
        self.all_hrimage_paths = [str(path) for path in all_hrimage_paths]
        #self.mean = np.array(mean).reshape((1, 1, 3))
        #self.std = np.array(std).reshape((1, 1, 3))

    def __getitem__(self, index):
        lrimg = cv2.imread(self.all_lrimage_paths[index])
        #lrimg = cv2.resize(lrimg, (self.img_size, self.img_size))
        lrimg = lrimg / 255.
        #lrimg = (lrimg - self.mean) / self.std
        lrimg = np.transpose(lrimg, [2, 0, 1])
        lrimg = np.resize(lrimg,(3,40,64))
        lrimg = torch.tensor(lrimg, dtype=torch.float32)

        hrimg = cv2.imread(self.all_hrimage_paths[index])
        #hrimg = cv2.resize(hrimg, self.img_size, self.img_size)
        hrimg = hrimg / 255.
        #hrimg = (hrimg - self.mean) / self.std
        hrimg = np.transpose(hrimg, [2, 0, 1])
        hrimg = np.resize(hrimg,(3,160,256))
        hrimg = torch.tensor(hrimg, dtype=torch.float32)
        return lrimg, hrimg

    def __len__(self):
        return len(self.all_lrimage_paths)
    def __len__(self):
        return len(self.all_hrimage_paths)