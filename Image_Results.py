import numpy as np
import cv2 as cv
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

no_of_dataset = 1


def Image_Results():
    for n in range(no_of_dataset):
        Orig = np.load('Image.npy', allow_pickle=True)
        segment = np.load('Preprocess_Image.npy', allow_pickle=True)
        # Gt = np.load('Ground_Truth_' + str(n + 1) + '.npy', allow_pickle=True)

        ind = [13, 145, 236, 400, 589]
        for j in range(len(ind)):
            original = Orig[ind[j]]
            seg = segment[ind[j]]
            # # GT = Gt[ind[j]]
            # fig, ax = plt.subplots(1, 2)
            # plt.suptitle("Image %d" % (j + 1), fontsize=20)
            # plt.subplot(1, 2, 1)
            # plt.title('Orig')
            # plt.imshow(original)
            # plt.subplot(1, 2, 2)
            # plt.title('Pre_process')
            # plt.imshow(seg)
            # # plt.subplot(1, 3, 3)
            # # plt.title('Seg')
            # # plt.imshow(seg)
            # plt.show()

            cv.imshow('Original Image', original)
            cv.imshow('Segmented Image', seg)
            cv.waitKey(0)
            # cv.imwrite('./Results/Image_Results/orig-' + str(j + 1) + '.png', original)
            # # cv.imwrite('./Results/Image_Results/Dataset' + str(n + 1) + '-Ground_Truth-' + str(j + 1) + '.png', GT)
            # cv.imwrite('./Results/Image_Results/Preprocess-' + str(j + 1) + '.png', seg)



def Sample_Images():
    for n in range(no_of_dataset):
        Orig = np.load('Image.npy', allow_pickle=True)
        ind = [13, 208, 302, 481, 532, 598]
        fig, ax = plt.subplots(2, 3)
        plt.suptitle("Sample Images from Dataset " + str(n+1))
        plt.subplot(2, 3, 1)
        plt.title('Image-1')
        plt.imshow(Orig[ind[0]])
        plt.subplot(2, 3, 2)
        plt.title('Image-2')
        plt.imshow(Orig[ind[1]])
        plt.subplot(2, 3, 3)
        plt.title('Image-3')
        plt.imshow(Orig[ind[2]])
        plt.subplot(2, 3, 4)
        plt.title('Image-4')
        plt.imshow(Orig[ind[3]])
        plt.subplot(2, 3, 5)
        plt.title('Image-5')
        plt.imshow(Orig[ind[4]])
        plt.subplot(2, 3, 6)
        plt.title('Image-6')
        plt.imshow(Orig[ind[5]])
        plt.show()
        # cv.imwrite('./Results/Sample_Images/img-' + str(0 + 1) + '.png', Orig[ind[0]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(1 + 1) + '.png', Orig[ind[1]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(2 + 1) + '.png', Orig[ind[2]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(3 + 1) + '.png', Orig[ind[3]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(4 + 1) + '.png', Orig[ind[4]])
        # cv.imwrite('./Results/Sample_Images/img-' + str(5 + 1) + '.png', Orig[ind[5]])


if __name__ == '__main__':
    Image_Results()
    Sample_Images()
