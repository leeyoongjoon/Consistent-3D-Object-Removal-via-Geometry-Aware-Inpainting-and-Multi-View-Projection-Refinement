import cv2
import numpy as np
import glob
import os
imgpath='data/usid/skateboard/reference/mask'
savepath = 'data/usid/skateboard/reference/mask_dilate'
filename_list = sorted(glob.glob(os.path.join(imgpath, '*.jpg')) + glob.glob(os.path.join(imgpath, '*.png')))
os.makedirs(savepath,exist_ok=True)
for filename in filename_list:
    img = cv2.imread(filename)
    kernel = np.ones((5, 5), np.uint8)
    img = cv2.erode(img, kernel, iterations=0)
    img = cv2.dilate(img, kernel, iterations=20)

    savename='{}/{}'.format(savepath, filename.split('/')[-1])
    cv2.imwrite(savename, img.astype(np.uint8))

    
