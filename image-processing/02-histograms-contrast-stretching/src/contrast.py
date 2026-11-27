import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys

#function input is image, optional input is percent data to discard
#function output is new image, new image max intensity and new image min intensity
def stretching(img,percent=0):
    
    row, col = img.shape

    #if percent discard = 0, no need to do anything else, rmin and rmax will be same as original image
    if(percent == 0):
        rmin = np.amin(img)
        rmax = np.amax(img)
    #if percent discard != 0
    else:
        hist, bins = np.histogram(img.ravel(),256,[0,256]) #generate histogram
        cumhist = np.zeros(256) #create empty array to generate cumulative histogram into 
        pixeltotal = row*col
        for val in range(256):
            cumhist[val] = cumhist[val-1] + (hist[val]/pixeltotal)*100 #recursively generate cummulative histograme in percents (i.e 255 -> 100%)

        #get adjusted rmax value based on percent discarding
        for m in reversed(range(255)):  #for loop runs starting at 255 and going to 0
            if cumhist[m] < (100-percent):
                rmax = m
                break

        #get adjusted rmin value based on percent discarding
        for n in range(256): 
            if cumhist[n] > (0+percent):
                rmin = n + 1 
                break

        I = img.ravel()
        #take pixels we are "discarding" and set them to the new rmin and rmax for running through equation 
        for k in range(pixeltotal):
            if I[k] < rmin: 
                I[k] = rmin
            if I[k] > rmax:
                I[k] = rmax

    #get min and max intensity values, compute range
    imrange = rmax-rmin

    #creates a new empty array of the proper type for the contrast stretched image
    s = np.zeros([row,col], dtype=np.uint8)

    #calc gain and bias based on image is 8bit
    gain = 255/imrange
    bias = (255*rmin)/imrange
    
    #go through each value and apply contrast equation for new s image
    for i in range(row):
        for j in range(col):
            val = np.around(gain*img[i][j] - bias).astype('int8')
            s[i][j] = val

    #return new image s, and the rmin and rmax for s image
    return s, rmin, rmax

def main():

    #open the image from the command line input file name
    img = cv2.imread("../img/night_gray.png",0) #imports image as grayscale
    if img is None:
        sys.exit("Error! Could not read the image.")  #if file unable to open print error

    #apply transformations and write new images to disk
    linear, linrmin, linrmax = stretching(img.copy())
    cv2.imwrite("linear_stretch.jpg",linear)
    onepercent, onermin, onermax = stretching(img.copy(), 1)
    cv2.imwrite("onepercent.jpg",onepercent)
    fivepercent, fivermin, fivermax = stretching(img.copy(), 5)
    cv2.imwrite("fivepercent.jpg",fivepercent)

    
    #print intensity min and max values for original image and each transformation
    print("Original image rmin = ", np.amin(img), "and rmax = ", np.amax(img))
    print("Linear stretching resultant rmin = ", linrmin, "and rmax = ", linrmax)
    print("1% data removal stretching resultant rmin = ", onermin, "and rmax = ", onermax)
    print("5% stretching resultant rmin = ", fivermin, "and rmax = ", fivermax)

    #show original image and transformed images
    cv2.imshow('Original Image', img)
    cv2.imshow('Linear Stretched Image', linear)
    cv2.imshow('Discarded 1% Stretched Image', onepercent)
    cv2.imshow('Discarded 5% Stretched Image', fivepercent)
    cv2.waitKey(0) # waits until a key is pressed
    cv2.destroyAllWindows() # destroys the windows

    #plot and show original image histogram
    plt.hist(img.ravel(),bins=256,range=[0,256])
    plt.title("Original Image")
    plt.xlabel("Intensity")
    plt.ylabel("Count")
    plt.savefig("original_hist.jpg")
    plt.show()

    #plot and show stretched images histograms in single window
    figure, (ax1,ax2,ax3) = plt.subplots(1,3,figsize=(30, 5))
    ax1.hist(linear.ravel(),bins=256,range=[0,256])
    ax1.set_title("Linear Stretch Image")
    ax1.set_xlabel("Intensity")
    ax1.set_ylabel("Count")
    ax2.hist(onepercent.ravel(),bins=256,range=[0,256])
    ax2.set_title("Stretch Image, Discarding 1% of Data")
    ax2.set_xlabel("Intensity")
    ax3.hist(fivepercent.ravel(),bins=256,range=[0,256])
    ax3.set_title("Stretch Image, Discarding 5% of Data")
    ax3.set_xlabel("Intensity")
    plt.savefig("transformed_hists.jpg")
    plt.show()
    

if __name__ == "__main__":
    main()

