import numpy as np
import matplotlib.pyplot as plt
import cv2
import math
import sys


def Translate(img, tx, ty):

    row, col = img.shape
    M = np.float32([[1,0,tx],[0,1,ty]])
    trans = cv2.warpAffine(img, M, (col, row))
        
    return trans

def CropScale(img, x1, y1, x2, y2, s):

    crop = img[y1:y2, x1:x2]
    crop_scale = cv2.resize(crop, None, fx=s, fy=s, interpolation = cv2.INTER_CUBIC)

    return crop_scale

def Vertical_Flip(img):

    vert = cv2.flip(img, 0) 

    return vert

def Horizontal_Flip(img):

    horiz = cv2.flip(img, 1) 

    return horiz

def Rotate(img, angle):
    
    row, col = img.shape
    M = cv2.getRotationMatrix2D(((col-1)/2.0,(row-1)/2.0), angle, 1)
    rotate = cv2.warpAffine(img, M, (col,row))

    return rotate

def Fill(img, x1, y1, x2, y2, val):

    img[y1:y2, x1:x2] = val

    return img

def main():

    img = cv2.imread("../img/Naka1_small.tif", 0) # read in as gray
    if img is None:
        sys.exit("Error! Could not read the images.")  #if file unable to open print error


    # Geometric transformations 
    # Reference: https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html

    # Translation tx=500, ty=400
    trans = Translate(img.copy(), 500, 400)
    cv2.imshow('Translated Image',trans)
    cv2.imwrite("translated.jpg", trans)
    cv2.waitKey(0)

    # Crop Scale x1=500, y1=1, x2=1000, y2=800, s=0.5 (half size in x and y)
    crop_scale = CropScale(img.copy(), 500, 1, 1000, 800, 0.5)
    cv2.imshow("Cropped and Scaled Image", crop_scale)
    cv2.imwrite("crop_scale.jpg", crop_scale)
    cv2.waitKey(0)

    # Vertical Flip
    vert_flip = Vertical_Flip(img.copy())
    cv2.imshow("Vertical Flipped Image", vert_flip)
    cv2.imwrite("vert_flip.jpg", vert_flip)
    cv2.waitKey(0)

    # Horizontal Flip
    horiz_flip = Horizontal_Flip(img.copy())
    cv2.imshow("Horizontal Flipped Image", horiz_flip)
    cv2.imwrite("horiz_flip.jpg", horiz_flip)
    cv2.waitKey(0)

    # Rotate angle=30
    ang = 30
    rotate = Rotate(img.copy(), ang)
    cv2.imshow("Rotated %d Image" %ang, rotate)
    cv2.imwrite("rotate.jpg", rotate)
    cv2.waitKey(0)

    # Fill x1=500, y1=1, x2=1000, y2=800, val=150
    filled = Fill(img.copy(), 500, 1, 1000, 800, 150)
    cv2.imshow("Filled Image", filled)
    cv2.imwrite("fill.jpg", filled)
    cv2.waitKey(0)


    # Edge detection and histogram of gradient orientations
    # run for two scales
    scales = [3, 11]

    for s in range(2):

        Ix = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=scales[s]) 
        plt.imshow(Ix, cmap="gray")
        plt.title("Derivative of X (Ix) at Scale k=%d" %scales[s])
        plt.savefig("ix_scale%d.jpg" %scales[s])
        plt.show()

        Iy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=scales[s]) 
        plt.imshow(Iy, cmap="gray")
        plt.title("Derivative of Y (Iy) at Scale k=%d" %scales[s])
        plt.savefig("iy_scale%d.jpg" %scales[s])
        plt.show()

        M = np.sqrt((Ix*Ix) + (Iy*Iy))
        plt.imshow(M, cmap="gray")
        plt.title("Magnitude at Scale k=%d" %scales[s])
        plt.savefig("magnitude_scale%d.jpg" %scales[s])
        plt.show()

        orientation = np.arctan2(Iy, Ix) * (180/np.pi)
        orientation_ravel = orientation.ravel()
        orientation_ravel[orientation_ravel < 0] +=360
        plt.hist(orientation_ravel, bins=360)
        plt.title("Orientation at Scale k=%d" %scales[s])
        plt.savefig("orientation_scale%d.jpg" %scales[s])
        plt.show()
    


if __name__ == "__main__":
    main()