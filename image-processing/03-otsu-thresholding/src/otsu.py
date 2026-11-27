import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys
import time

#Inputs - Image
#Outputs - Otsu Threshold Value
def otsuthresh(img):

    hist, bins = np.histogram(img.ravel(),256,[0,256]) #generate histogram
    cumsum = 0
    for i in range(256):
        cumsum = cumsum + hist[i]*i

    pixeltotal = len(img.ravel())
    mu = cumsum / pixeltotal #computes mu for whole image

    #ignoring 255 itself as a thresholding value as it would be meaningless
    q1 = np.zeros(255)
    P = np.zeros(255)
    mu1 = np.zeros(255)
    mu2 = np.zeros(255)
    sigmab = np.zeros(255)

    #intializing variables for recursion, thresholding can not occur at 0, values are just used for recursion
    P[0] = hist[0]/pixeltotal
    q1[0] = P[0]
    mu1[0] = 0
    mu2[0] = mu - mu1[0]
    sigmab[0] = 0

    #calculating between-class variance for each threshold value t 
    for t in range(1,255):
        P[t] = hist[t]/pixeltotal
        q1[t] = q1[t-1] + P[t]
        if(q1[t] != 0):
            mu1[t] = (q1[t-1]*mu1[t-1] + t*P[t])/q1[t]
            mu2[t] = (mu - q1[t]*mu1[t])/(1-q1[t])
            sigmab[t] = q1[t]*(1-q1[t])*((mu1[t] - mu2[t])**2)


    threshold = np.argmax(sigmab) #find the index where between class variance is maximized, this is threshold value
    
    return threshold
    
#Applies Otsu and prints results
def main ():
    #open the input images
    lungs = cv2.imread("../img/lungs.jpg",0)
    river = cv2.imread("../img/river.jpg")
    square = cv2.imread("../img/square.jpg",0)
    if lungs is None or river is None or square is None:
        sys.exit("Error! Could not read the images.")  #if file unable to open print error

    images = [lungs, river, square]
    titles = ["Lungs", "River", "Square"] #titles for histograms and images
    channels = ["Blue", "Green", "Red"] #color channels for histograms and images, cv2 read in as BGR

    #plot and save original images histograms 
    for show in range(3):
        plt.hist(images[show].ravel(), bins=256, range=[0,256])
        plt.title("Original Histogram %s" %(titles[show]))
        plt.xlabel("Intensity")
        plt.ylabel("Count")
        plt.savefig("Original_Image_Histogram_%s.png" %(titles[show]))
        plt.show()

    #plot and save river images and histograms by color channel
    for m in range(3):
        cv2.imwrite("Original_Image_River_Color_Channel_%s.jpg" %(channels[m]), river[:,:,m])
        plt.hist(river[:,:,m].ravel(), bins=256, range=[0,256])
        plt.title("River Color Channel %s Histogram" %(channels[m]))
        plt.xlabel("Intensity")
        plt.ylabel("Count")
        plt.savefig("Original River Color Channel %s Histogram" %(channels[m]))
        plt.show()
    
    #compute Otsu threshold for lungs and apply and save image
    start1 = time.time() #start counting to see how long myimhist takes to run
    lungthresh = otsuthresh(lungs)
    end1 = time.time() #end time counting 
    print("Lungs Otsu Thresholding Run Time - ", round((end1-start1),4), "Seconds") #print time
    threshvalue, lungs_otsu = cv2.threshold(lungs, lungthresh, 255, cv2.THRESH_BINARY)
    print("The Otsu threshold calculated for the lungs image is: %.1f" %threshvalue) #print calculated threshold value
    cv2.imwrite("Lungs_Otsu_Threshold.jpg", lungs_otsu)
    cv2.imshow("Lungs Otsu", lungs_otsu)
    cv2.waitKey(0) # waits until a key is pressed

    #compute Otsu threshold for each river color channel and apply and save image
    riverthresh = np.zeros(3)
    for i in range(3):
        start2 = time.time() #start counting to see how long myimhist takes to run
        riverthresh[i] = otsuthresh(river[:,:,i])
        end2 = time.time() #end time counting 
        print(channels[i], "Channel River Otsu Thresholding Histogram Run Time - ", round((end2-start2),4), "Seconds") #print time
        threshvalue, river_otsu = cv2.threshold(river[:,:,i], riverthresh[i], 255, cv2.THRESH_BINARY)
        print("The Otsu threshold calculated for the river image %s channel is: %.1f" %(channels[i],threshvalue)) #print calculated threshold value
        cv2.imwrite("River_Otsu_%s_Channel.jpg" %(channels[i]), river_otsu)
        cv2.imshow("River Otsu Channel %s" %(channels[i]), river_otsu)
        cv2.waitKey(0) # waits until a key is pressed
    
    #compute Otsu threshold for square and apply and save image
    start3 = time.time() #start counting to see how long myimhist takes to run
    squarethresh = otsuthresh(square)
    end3 = time.time() #end time counting 
    print("Square Otsu Thresholding Run Time - ", round((end3-start3),4), "Seconds") #print time
    threshvalue, square_otsu = cv2.threshold(square, squarethresh, 255, cv2.THRESH_BINARY)
    print("The Otsu threshold calculated for the square image is: %.1f" %threshvalue) #print calculated threshold value
    cv2.imwrite("Square_Otsu_Threshold.jpg", square_otsu)
    cv2.imshow("Square Otsu", square_otsu)
    cv2.waitKey(0) # waits until a key is pressed


if __name__ == "__main__":
    main()

