import os
import cv2
import cv2 as cv
import numpy as np
import pandas as pd
from sklearn.preprocessing import Normalizer


def read_Dataset(path_dir):
    in_dir = os.listdir(path_dir)
    Images = []
    Target = []
    for i in range(len(in_dir)):
        file_dir = path_dir + '/' + in_dir[i]
        file = os.listdir(file_dir)
        for j in range(len(file)):  # len(file)
            print(i, j)
            file_name = file_dir + '/' + file[j]
            data = cv2.imread(os.path.join(file_name))
            resize_image = cv2.resize(data, (512, 512))
            Images.append(resize_image)
            Target.append(i)

    return Images, Target


# Read Dataset 1
an = 0
if an == 1:
    out_dir = './Dataset'
    data, Target = read_Dataset(out_dir)
    np.save('Image.npy', data)

    # unique coden
    df = pd.DataFrame(Target)
    uniq = df[0].unique()
    Tar = np.asarray(df[0])
    target = np.zeros((Tar.shape[0], len(uniq)))  # create within rage zero values
    for uni in range(len(uniq)):
        index = np.where(Tar == uniq[uni])
        target[index[0], uni] = 1

    np.save('Target.npy', target)

# Image Pre-processing using  Filtering Method
an = 0
if an == 1:
    Images = np.load('Image.npy', allow_pickle=True)
    Preprocess = []
    image1 = []
    for i in range(len(Images)):
        print(i)
        image = Images[i]
        img = np.zeros(image.shape, dtype=np.uint8)
        bilateral = cv.bilateralFilter(image, 15, 75, 75)
        alpha = 1.5  # Contrast control (1.0-3.0)
        beta = 0  # Brightness control (0-100)
        prep = cv.convertScaleAbs(bilateral, alpha=alpha, beta=beta)  # Contrast Enhancement

        data = cv2.resize(prep, (512, 512))
        image = cv2.resize(image, (512, 512))

        Preprocess.append(data)
        image1.append(image)
        # cv.imshow('Org_Image', image)
        # cv.imshow('Scl_Image', data)
        # cv.waitKey(0)
    np.save('Image.npy', image1)
    np.save('Preprocess_Image.npy', Preprocess)
