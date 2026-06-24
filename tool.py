#tool of SRGAN

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.image as mpimg 
import cv2

def rgb(I):
    b,g,r = cv2.split(I)
    I_p = cv2.merge((r,g,b))
    return I_p

def back_ward(loss,opt):
    '''完成反向传播'''
    loss.backward(retain_graph=True)
    opt.step()
    opt.zero_grad()

def make_mix(batch_size):
    '''随机生成分类对抗性标签'''
    m = np.random.randint(0,2,1)
    mix = []
    for i in range(batch_size):
        mix.append(m)
    mix = np.array(mix)
    mix = np.ravel(mix)  #数组拉平至一维
    mix = torch.tensor(mix)
    return mix

def make_one_channel(img):
    '''三通道图像转换为灰度图'''
    lenna = img
    channel,row, col = lenna.shape
    lenna_gray = np.zeros((row, col))
    for r in range(row):
        for l in range(col):
            lenna_gray[r, l] = 1 / 3 * lenna[0,r, l] + 1 / 3 * lenna[1,r, l] + 1 / 3 * lenna[2,r, l]
    return lenna_gray