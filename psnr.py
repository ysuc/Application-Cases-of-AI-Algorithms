#psnr


import cv2
import numpy as np
import math

def psnr1(imgs1, imgs2,t):
   img1 = imgs1[t-1]
   img2 = imgs2[t-1]
   mse = np.mean((img1/1.0 - img2/1.0) ** 2 )
   if mse < 1.0e-10:
      return 100
   return 10 * math.log10(255.0**2/mse)


def psnr2(imgs1, imgs2,t):
   img1 = imgs1[t-1]
   img2 = imgs2[t-1]
   mse = np.mean( (img1/255. - img2/255.) ** 2 )
   if mse < 1.0e-10:
      return 100
   PIXEL_MAX = 1
   return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))
