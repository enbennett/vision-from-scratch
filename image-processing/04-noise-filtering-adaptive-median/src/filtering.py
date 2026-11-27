import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys
import time
from scipy.ndimage import minimum_filter
from scipy.ndimage import maximum_filter

def mse(I1, I2):

    M, N = I1.shape #shape is same for I1 and I2
    #change data type to avoid overflow error
    #(float64, not float16: under NumPy 2's casting rules a float16 running sum overflows to inf/nan)
    I1 = np.float64(I1)
    I2 = np.float64(I2)
    mse = 0.0

    for row in range(0,M):
        for col in range(0,N):
            sub = I1[row][col] - I2[row][col]
            mse = mse + sub**2

    mse = mse/(M*N)

    return mse

def StageA(img, row, col, x, y, s, smax, count):

    #if img[x][y] is an edge compared to window size return original pixel value
    if( x<(s//2) or x>(row-1-s//2) or y<(s//2) or y>(col-1-s//2)): 
        return img[x][y]
    
    #calculate image window
    window = img[x-s//2 : x+s//2+1, y-s//2 : y+s//2+1]
  
    #calculate min, max, and median
    zmax = maximum_filter(window,s)[s//2][s//2]
    zmin = minimum_filter(window,s)[s//2][s//2]
    zmed = cv2.medianBlur(window,s)[s//2][s//2]
    zxy = window[s//2][s//2]

    #if median is between the min and max go to stage B, else try to increase window
    if zmed>zmin and zmax>zmed:
        return StageB(s, zmax, zmin, zmed, zxy, count)
    else:
        if s+2 <= smax:
            s = s+2
            return StageA(img, row, col, x, y, s, smax, count)
        else:
            count[s] = count[s] + 1 #count recovered pixels by window size
            return zmed

def StageB(s, zmax, zmin, zmed, zxy, count):

    #if pixel value is bewteen min and max it is not noise, return value, else return calculated median 
    if zxy>zmin and zmax>zxy:
        return zxy
    else:
        count[s] = count[s] + 1 #count recovered pixels by window size
        return zmed

def AdaptiveMedian(img, smax):

    count = np.zeros(smax+1) #initialize recovered-pixel counts by window size
    row, col = img.shape
    img_filtered = np.zeros([row,col], dtype=np.uint8) #creates a new empty array of the proper type for the filtered image
    s = 3 #give a starting window size
    
    for x in range(row): 
        for y in range(col):
            img_filtered[x][y] = StageA(img, row, col, x, y, s, smax, count) #fill in values to new image
    
    return img_filtered, count

def main():
    #open the input images
    test1 = cv2.imread("../img/Test1.png",0)
    test1noise1 = cv2.imread("../img/Test1Noise1.png",0)
    test1noise2 = cv2.imread("../img/Test1Noise2.png",0)
    test2 = cv2.imread("../img/Test2.png",0)
    test2noise2 = cv2.imread("../img/Test2Noise2.png",0)
    if test1 is None or test1noise1 is None or test1noise2 is None or test2 is None or test2noise2 is None:
        sys.exit("Error! Could not read the images.")  #if file unable to open print error

    # Gaussian and median filtering
    gaus = [2, 7] #gaussian filter sigmas
    meds = [7, 19] #median filter sizes
    tests = [test1noise1, test1noise2] #test images

    #Unrocessed MSE
    for image in range(2): 
        noisy_err = mse(test1.copy(), tests[image].copy())
        print("The error for the unprocessed noisy image (test 1 noise %d) is %.2f" %(image+1, noisy_err))
    
    #Median Filtering
    for kern in range(2): #for each median kernel size
        for image in range(2): #for each test image
            med_test = cv2.medianBlur(tests[image],meds[kern]) #edges in built-in function are handled through BORDER REPLICATE per documentation
            cv2.imwrite("med_%dx%d_test1noise%d.jpg" %(meds[kern], meds[kern], image+1), med_test)
            cv2.imshow("Median Filter %d x %d Test 1 Noise %d" %(meds[kern], meds[kern], image+1), med_test)
            cv2.waitKey(0)
            med_err = mse(test1.copy(), med_test.copy()) #compute MSE
            print("The error for median filter %d x %d (test 1 noise %d) is: %.2f" %(meds[kern], meds[kern], image+1, med_err))

    #Gaussian Filtering
    for sigma in range(2): #for each sigma size
        for image in range(2): #for each test image
            gaus_test = cv2.GaussianBlur(tests[image],(0,0),gaus[sigma]) #edges in built-in function are handled through BORDER REFLECT per documentation
            cv2.imwrite("gaus_sigma_%d_test1noise%d.jpg" %(gaus[sigma], image+1), gaus_test)
            cv2.imshow("Gaussian Sigma = %d Test 1 Noise %d" %(gaus[sigma], image+1), gaus_test)
            cv2.waitKey(0)
            gaus_err = mse(test1.copy(), gaus_test.copy()) #compute MSE
            print("The error for gausian filter sigma = %d (test 1 noise %d) is: %.2f" %(gaus[sigma], image+1, gaus_err))

    # Adaptive median filtering
    originals = [test1, test2]
    tests = [test1noise2, test2noise2] #test images
    Smax = [7, 19] #Smax values

    #Unprocessed MSE values
    for i in range(2):
        noisy_err = mse(originals[i].copy(), tests[i].copy())
        print("The error for the unprocessed noisy image (test %i noise 2) is %.2f" %(i+1, noisy_err))

    
    #Adaptive Median Filtering
    for t in range(2): #for each test image
        for s in range(2): #for each Smax

            #running adaptive median function and timing process time
            start = time.time() 
            adaptmed, count = AdaptiveMedian(tests[t].copy(), Smax[s])
            end = time.time()
            print("The processing time for the adaptive median filter on Test %i Noise 2 with Smax of %d is %.2f" %(t+1, Smax[s], end-start))
            
            #plotting pixel recovery count results
            print(count)
            x = np.arange(Smax[s]+1)
            plt.figure(figsize=(10, 10))
            plt.plot(x, count, "o")
            plt.xticks(x)
            for i in range(len(count)):
                plt.text(x[i], count[i], "%.1f" %(count[i]), fontsize=7.5) #to label datapoints on graphs
            plt.title("Recovered Pixels by Window Size for Test %i Noise 2 Smax = %i" %(t+1, Smax[s]))
            plt.savefig("Recovered Pixels by Window Size for Test %i Noise 2 Smax = %i" %(t+1, Smax[s]))
            
            #computing MSE, also computed for cropped images just for discussion purposes about how edge pixels effect MSE
            noisy_err_test = mse(originals[t].copy(), adaptmed.copy())
            m, n = originals[t].shape
            crop_original = originals[t].copy()
            crop_original = crop_original[Smax[s]//2 : m-Smax[s]//2, Smax[s]//2 : n-Smax[s]//2]
            crop_adapt = adaptmed[Smax[s]//2 : m-Smax[s]//2, Smax[s]//2 : n-Smax[s]//2]
            noisy_err_crop = mse(crop_original, crop_adapt)
            print("The error for the median filtered (Smax = %d) processed noisy image (test %i noise 2) versus original image test %i is %.2f" %(Smax[s], t+1, t+1, noisy_err_test))
            print("The error for the median filtered (Smax = %d) cropped image test %i noise 2 is %.2f" %(Smax[s], t+1, noisy_err_crop))
            
            #write and save adaptive median filtering results
            cv2.imwrite("adaptive_med_test%i_smax%d.jpg" %(t+1, Smax[s]), adaptmed)
            cv2.imshow("Adaptive Median Filter for Test %i Smax = %d" %(t+1, Smax[s]), adaptmed)
            cv2.waitKey(0)


if __name__ == "__main__":
    main()