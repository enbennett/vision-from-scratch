import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys

#open the rgb image from the command line input file name
grayimg = cv2.imread(sys.argv[1],0)
if grayimg is None:
    sys.exit("Error! Could not read the image.")  #if file unable to open print error


thresh = np.uint8(sys.argv[3]) #convert command line argument into threshold number

row,col = grayimg.shape #returns rows, columns present in image
binimg = np.zeros([row,col], dtype=np.uint8) #creates a new empty array of the proper type for the binarized image
#for each row and column the grayscale value is checked against threshold value using if statements and if less set to 0, if greater or equal set to 255
for i in range (0,row):
    for j in range (0,col):
        if grayimg[i][j]<thresh:
            binimg[i][j]=0
        elif grayimg[i][j]>=thresh:
            binimg[i][j]=255

#write binarized values to new image using command line output file name  
cv2.imwrite(sys.argv[2], binimg)



"""
I used the following code to check my transformations
1. The build in CV2 binarization threshold function
threshout, binimg = cv2.threshold(grayimg,thresh,255,cv2.THRESH_BINARY)

2. Generated histogram plots to verify before and after results
grayhist = cv2.calcHist([grayimg],[0],None,[256],[0,256])
plt.plot(grayhist)
plt.title("Grayscale Histogram")
binhist = cv2.calcHist([binimg],[0],None,[256],[0,256])
plt.plot(binhist)
plt.title("Threshold Histogram")


"""
