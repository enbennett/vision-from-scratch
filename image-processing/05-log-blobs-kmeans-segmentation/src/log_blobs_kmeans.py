import numpy as np
import matplotlib.pyplot as plt
import scipy 
import cv2
import sys

# function to simplfy the show and write image lines withing main function body
def saveShow(title, image, save=0, name=""):

    if save == 1: # if we are saving write to file
        cv2.imwrite("%s.jpg" %name, image)
        cv2.imshow("%s" %title, image)
        cv2.waitKey(0)
    elif save != 1: # if not saving just show
        cv2.imshow("%s" %title, image)
        cv2.waitKey(0)

def kmeans(img, features, k, criteria, attempts):

    # code for reshaping reference from https://docs.opencv.org/3.4/d1/d5c/tutorial_py_kmeans_opencv.html

    kmean = img.reshape(-1,features)
    kmean = np.float32(kmean)
    ret, label, center = cv2.kmeans(kmean, k, None, criteria, attempts, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    clusters = center[label.flatten()]
    new_img = clusters.reshape(img.shape)

    return ret, new_img

def main():

    #open the input images
    glomtumor = cv2.imread("../img/GlomusTumor6.jpg")
    cancer = cv2.imread("../img/metastatic-breast-cancer.jpg")
    if glomtumor is None or cancer is None:
        sys.exit("Error! Could not read the images.")  #if file unable to open print error
    
# Preprocessing
    
    # show original images
    saveShow("Original Glomus Tumor Image", glomtumor)
    saveShow("Original Metastatic Breast Cancer Image", cancer)

    # show each color channel
    saveShow("Blue Glomus Tumor Image", glomtumor[:,:,0], 1, "blue_glom")
    saveShow("Green Glomus Tumor Image", glomtumor[:,:,1], 1, "green_glom")
    saveShow("Red Glomus Tumor Image", glomtumor[:,:,2], 1, "red_glom")
    saveShow("Blue Metastatic Breast Cancer Image", cancer[:,:,0], 1, "blue_cancer")
    saveShow("Green Metastatic Breast Cancer Image", cancer[:,:,1], 1, "green_cancer")
    saveShow("Red Metastatic Breast Cancer Image", cancer[:,:,2], 1, "red_cancer")
    
    # Gaussian Filtering - calculate my own sigma
    sig = 3/6 #I want a 3 x 3 small gaussian filter
    blur_glom = cv2.GaussianBlur(glomtumor, (0,0), sig)
    saveShow("Blurred Glomus Tumor Image", blur_glom, 1, "glom_blur")
    blur_cancer = cv2.GaussianBlur(cancer, (0,0), sig)
    saveShow("Blurred Metatstatic Breast Cancer Image", blur_cancer, 1, "blur_cancer")

    
# Scale-normalized LoG blob detection

    # select for specifically red channel to get best results based on input colors
    gray_glom = glomtumor[:,:,2]
    gray_cancer = cancer[:,:,2]

    # create array of sigma values to check
    sigmas = [1, 2, 3, 4, 5]
    
    for i in range(len(sigmas)): # for each sigma

        # glom tumor
        log_glom = scipy.ndimage.gaussian_laplace(gray_glom, sigmas[i], output = np.float64) # apply built in LOG
        log_glom = (sigmas[i]*sigmas[i])*(log_glom) # normalize by multiplying by sigma squared
        plt.imshow(log_glom, cmap="gray") # plot using plt.imshow as cv2.imshow assumes no negative #s
        plt.title("Glomus Tumor Image Laplace of Gaussian at Sigma = %d" %sigmas[i])
        plt.savefig("log_glom_sigma_%d.jpg" %sigmas[i])
        plt.show()
        #plt.hist(log_glom) 
        #plt.show()
        threshval, log_glom_bin_mask = cv2.threshold(log_glom, 20, 255, cv2.THRESH_BINARY) #create binary mask
        saveShow("Glomus Tumor Image Laplace of Gaussian at Sigma = %d Binary Mask" %sigmas[i], log_glom_bin_mask, 1, "bin_mask_log_glom_sigma_%d.jpg" %sigmas[i])
        
        # cancer image
        log_cancer = scipy.ndimage.gaussian_laplace(gray_cancer, sigmas[i], output = np.float64)
        log_cancer = (sigmas[i]*sigmas[i])*(log_cancer)
        plt.imshow(log_cancer, cmap="gray")
        plt.title("Metastatic Breast Cancer Image Laplace of Gaussian at Sigma = %d" %sigmas[i])
        plt.savefig("log_cancer_sigma_%d.jpg" %sigmas[i])
        plt.show()
        #plt.hist(log_cancer)
        #plt.show()
        threshval, log_cancer_bin_mask = cv2.threshold(log_cancer, 25, 255, cv2.THRESH_BINARY)
        saveShow("Metastatic Breast Cancer Image Laplace of Gaussian at Sigma = %d Binary Mask" %sigmas[i], log_cancer_bin_mask, 1, "bin_mask_log_cancer_sigma_%d.jpg" %sigmas[i])

         
# K-means segmentation

    # criteria determination from refernce https://docs.opencv.org/3.4/d1/d5c/tutorial_py_kmeans_opencv.html
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1)
    
    # cluster values for k which we will test
    clusters = [2, 3, 4, 5, 6]

    # I've written my own function to resize based on number of features, use the built-in kmeans and resize output again
    # def kmeans(img, features, k, criteria, attempts): 
    
    # feature one - intensity do gray scale not color channel 

    # convert preprocessed images to grayscale
    gray_blur_glom = cv2.cvtColor(blur_glom, cv2.COLOR_BGR2GRAY)
    saveShow("Grayscale Converted Glomus Tumor Image", gray_blur_glom, 1, "gray_blur_glom")
    gray_blur_cancer = cv2.cvtColor(blur_cancer, cv2.COLOR_BGR2GRAY)
    saveShow("Grayscale Metastatic Cancer Image", gray_blur_cancer, 1, "gray_blur_cancer")

    # for all cluster values apply k-means and threshold
    for i in range(len(clusters)):
        ret, gray_glom_kmean_intense = kmeans(gray_blur_glom, 1, clusters[i], criteria, 50)
        print("The compactness of intensity k-means (k = %d) for the glomus image is %.2f" %(clusters[i], ret))
        saveShow("K-Means by Intensity Glomus Tumor Image K = %d" %clusters[i], gray_glom_kmean_intense, 1, "gray_glom_kmean_intense_k%d" %clusters[i])
        #plt.hist(gray_glom_kmean_intense)
        #plt.show()
        threshval, gray_glom_kmean_bin_mask = cv2.threshold(-gray_glom_kmean_intense, 150, 255, cv2.THRESH_BINARY)
        saveShow("K-Means by Intensity Glomus Tumor Binary Mask K = %d" %clusters[i], gray_glom_kmean_bin_mask, 1, "gray_glom_kmean_bin_mask_k%d" %clusters[i])
        
        ret, gray_cancer_kmean_intense = kmeans(gray_blur_cancer, 1, clusters[i], criteria, 50)
        print("The compactness of intensity k-means (k = %d) for the cancer image is %.2f" %(clusters[i], ret))
        saveShow("K-Means by Intensity Metastatic Breast Cancer Image K = %d" %clusters[i], gray_cancer_kmean_intense, 1, "gray_cancer_kmean_intense_k%d" %clusters[i])
        #plt.hist(gray_cancer_kmean_intense)
        #plt.show()
        threshval, gray_cancer_kmean_bin_mask = cv2.threshold(-gray_cancer_kmean_intense, (120+clusters[i]*3), 255, cv2.THRESH_BINARY)
        saveShow("K-Means by Intensity Metastatic Breast Cancer Binary Mask K = %d" %clusters[i], gray_cancer_kmean_bin_mask, 1, "gray_cancer_kmean_bin_mask_k%d" %clusters[i])
    
    # feature two - color channel  

    #inputs are preprocessed images
    #for all cluster values apply k-means and threshold, thresholding was done through selecting the red channel
    for i in range(len(clusters)):
        ret, glom_kmean_color = kmeans(blur_glom, 3, clusters[i], criteria, 50)
        print("The compactness of color k-means (k = %d) for the glomus image is %.2f" %(clusters[i], ret))
        saveShow("K-Means by Color Glomus Tumor Image K = %d" %clusters[i], glom_kmean_color, 1, "glom_kmean_color_k%d" %clusters[i])
        #plt.hist(glom_kmean_color[:,:,2])
        #plt.show()
        threshval, glom_kmean_color_bin_mask = cv2.threshold(-glom_kmean_color[:,:,2], 140, 255, cv2.THRESH_BINARY)
        saveShow("K-Means by Color Glomus Tumor Image K = %d" %clusters[i], glom_kmean_color_bin_mask, 1, "glom_kmean_color_bin_mask_k%d" %clusters[i])
        
        ret, cancer_kmean_color = kmeans(blur_cancer, 3, clusters[i], criteria, 50)
        print("The compactness of color k-means (k = %d) for the cancer image is %.2f" %(clusters[i], ret))        
        saveShow("K-Means by Color Metastatic Breast Cancer Image K = %d" %clusters[i], cancer_kmean_color, 1, "cancer_kmean_color_k%d" %clusters[i])
        #plt.hist(cancer_kmean_color[:,:,2])
        #plt.show()
        threshval, cancer_kmean_color_bin_mask = cv2.threshold(-cancer_kmean_color[:,:,2], (90+clusters[i]*3), 255, cv2.THRESH_BINARY)
        saveShow("K-Means by Color Metastatic Breast Cancer Image K = %d" %clusters[i], cancer_kmean_color_bin_mask, 1, "cancer_kmean_color_bin_mask_k%d" %clusters[i])
        
    
# Channel-difference segmentation

    # analyze different options for color channel subtractions
    saveShow("Blue and Red Channel Subtraction", (cancer[:,:,0]-cancer[:,:,2]), 1, "cancer_subtract_blue_red")
    saveShow("Green and Red Channel Subtraction", (cancer[:,:,1]-cancer[:,:,2]), 1, "cancer_subtract_green_red")
    saveShow("Blue and Green Channel Subtraction", (cancer[:,:,0]-cancer[:,:,1]), 1, "cancer_subtract_blue_green")
    saveShow("Red and Green Channel Subtraction", (cancer[:,:,2]-cancer[:,:,1]), 1, "cancer_subtract_red_green")
    saveShow("Red and Blue Channel Subtraction", (cancer[:,:,2]-cancer[:,:,0]), 1, "cancer_subtract_red_blue")
    saveShow("Green and Blue Channel Subtraction", (cancer[:,:,1]-cancer[:,:,0]), 1, "cancer_subtract_green_blue")

    # isolation is easiest when the blue and red channels are subtracted
    cancer_kmean_diff = kmeans((cancer[:,:,0]-cancer[:,:,2]), 1, 3, criteria, 50) 
    saveShow("K-Means Channel-Difference Metastatic Breast Cancer Image", cancer_kmean_diff, 1, "cancer_kmean_diff")
    row, col = cancer_kmean_diff.shape
    # segmentation via binary threshold built-in not possible as desired range selection was in between 170 and 190 
    for k in range(row):
        for j in range(col):
            if cancer_kmean_diff[k][j] < 170: 
                cancer_kmean_diff[k][j] = 0
            elif cancer_kmean_diff[k][j] > 190:
                cancer_kmean_diff[k][j] = 0
            else:
                cancer_kmean_diff[k][j] = 255
    saveShow("K-Means Channel-Difference Metastatic Breast Cancer Image", cancer_kmean_diff, 1, "cancer_kmean_diff_bin_mask")
    
if __name__ == "__main__":
    main()


    