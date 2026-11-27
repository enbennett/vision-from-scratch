import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys

#open the rgb image from the command line input file name
rgbimg = cv2.imread(sys.argv[1])
if rgbimg is None:
    sys.exit("Error! Could not read the image.")  #if file unable to open print error


row,col,channel = rgbimg.shape #returns rows, columns and channels present in image
grayimg = np.zeros([row,col,channel], dtype=np.uint8) #creates a new empty array of the proper type for the grayscale image
#for each row and column each red, blue and green color channel is combined with luminance weights and a grayscale value is generated (method is ver slow)
for i in range (0,row): 
    for j in range (0,col):
        grayimg[i][j] = 0.2989 * rgbimg[i,j,2] + 0.5871 * rgbimg[i,j,1] + 0.1140 * rgbimg[i,j,0]


#write gray values to new image using command line output file name
cv2.imwrite(sys.argv[2], grayimg)


"""
There are two other methods I used to check my output image-

1. Using the built in CV2 grayscale function
grayimg = cv2.cvtColor(rgbimg, cv2.COLOR_BGR2GRAY) - alternate way to create grayscale using CV2 functions

2. Splitting the image into blue, green and red channels and applying the function to each as a whole
blue,green,red = cv2.split(rgbimg)
grayimg = 0.2989 * red + 0.5871 * green + 0.1140 * blue

"""



