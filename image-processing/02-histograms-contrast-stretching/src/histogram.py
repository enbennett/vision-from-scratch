import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys
import time
import math

#function input is an image and number of bins
#function returns an x, y, and width value for plotting bar chart histogram
def myimhist(I,nbins,mask):

    array = I.ravel() #flattens image rows and columns to single 1-D array
    pixeltot = len(array) #gets total number of image pixels
    hist = np.zeros(nbins) 
    binwidth = 256/nbins #computes bin size by taking 256 (entire histogram bins) divided number of bins 

    for val in range(pixeltot):
        if mask[val] == 255: #want to only create histogram over white part of mask when mask is passed in 
            #divide array by binwidth to get histogram indexing value, use floor function to always round down 
            index = math.floor(array[val]/binwidth) #i.e. if intensity is 33 and bin width is 34, division results in 0.97 but we want pixel 33 in the 0-34 bin which is at index 0 sound needs to round down
            hist[index] += 1 #use newly created index value to count up in that bin of the histogram

    x = np.ceil(np.linspace(0, 255, nbins+1)) #creates x values for bins so that bars will plot nicely with no gaps, 
    #ceil bc intensities can only be whole numbers ex: 4 < 4.2 so edge would always be between 4 and 5, nbins+1 because linspace function counts 0 and 255 as items in array
    return x[:nbins], hist, binwidth #don't need the last 255 value in x-axis array as the width of bars will go to that value, bars plot on left edge

def main ():
    #open the input image
    img = cv2.imread("../img/rgb_stop.jpg")
    if img is None:
        sys.exit("Error! Could not read the image.")  #if file unable to open print error
    
    #open the input mask
    mask = cv2.imread("../img/mask_stop2.png",0)
    if mask is None:
        sys.exit("Error! Could not read the mask.")  #if file unable to open print error

    mask1 = mask.ravel() #making mask into 1D array to supply to function for partial histograms
    mask2 = np.full(shape=len(mask1), fill_value=255) #creating blank mask to supply to function for creating full histograms

    cv2.imshow("Original Image", img)
    cv2.imshow("Original Mask", mask)
    cv2.waitKey(0) # waits until a key is pressed
    cv2.destroyAllWindows() # destroys the windows

    colors = ["Blue", "Green", "Red"] #colors for graph titles
    barcolor = ['b', 'g', 'r'] #colors to make barchart bars colors
    nbins = [256, 16] #bin counts to compare
    masks = [mask2, mask1] #array of mask options, mask2 = blank (all 255), mask1 = ROI mask
    masklabel = ["Entire", "Partial"] #mask labels for graph titles

    #display all color channel images iteratively 
    for i in range(3):
        cv2.imshow("%s Channel" %(colors[i]), img[:,:,i])
        cv2.imwrite("%sChannel.jpg" %(colors[i]), img[:,:,i]) #write color chanel images to disk
        cv2.waitKey(0) # waits until a key is pressed
        cv2.destroyAllWindows() # destroys the windows
    
    #computes entire histograms and plots them using myimhist function above
    for i in range(3): #for each color value
        for j in range(2): #for each nbins input option
            for k in range(2): #for each mask option (mask or no mask)
                start = time.time() #start counting to see how long myimhist takes to run
                x, y, width = myimhist(img[:,:,i], nbins[j], masks[k]) 
                end = time.time() #end time counting when histogram has plotted
                print(colors[i], "Channel,", str(nbins[j]), "Bins,", masklabel[k], "Histogram Run Time - ", round((end-start),2), "Seconds") #print time
                plt.bar(x, y, width=width, align='edge', color=barcolor[i]) #plot bar graph
                title = colors[i] + " Channel " + str(nbins[j]) + " Bins (" + masklabel[k] + " Image Histogram)" #graph title
                save = title + ".png" #title to save figure to disk as
                plt.title(title)
                plt.xlabel("Intenstiy")
                plt.ylabel("Count")
                plt.savefig(save) #write each figure to disk
                plt.show()

if __name__ == "__main__":
    main()





