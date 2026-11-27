import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import gaussian_laplace
from skimage.feature import peak_local_max

def kmeans(img, features, k, criteria, attempts):

    # code for reshaping reference from https://docs.opencv.org/3.4/d1/d5c/tutorial_py_kmeans_opencv.html
    kmean = img.reshape(-1,features)
    kmean = np.float32(kmean)
    ret, label, center = cv2.kmeans(kmean, k, None, criteria, attempts, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    clusters = center[label.flatten()]
    new_img = clusters.reshape(img.shape)

    return new_img

def main():
    #reading in image, converting to gray also for later application
    input_path = "../img/GlomusTumor6_crp2.jpg"
    image = cv2.imread(input_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # filtering preprocess
    ksize=3
    img = cv2.GaussianBlur(image, (ksize,ksize),0)

    # APPLY K_MEANS
    # criteria determination from refernce https://docs.opencv.org/3.4/d1/d5c/tutorial_py_kmeans_opencv.html
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1)  
    glom_kmean_color = kmeans(img, 3, 3, criteria, 50)
    cv2.imwrite("GlomusTumor_Kmeans.jpg", glom_kmean_color)
    threshval, glom_kmean_color_bin_mask = cv2.threshold(-glom_kmean_color[:,:,2], 140, 255, cv2.THRESH_BINARY)
    plt.imshow(glom_kmean_color_bin_mask, cmap="gray")
    plt.title("K-Means Output")
    plt.savefig("kmean_output.jpg")
    plt.show()

    # apply closing followed by opening to remove suprious detections and close any holes 
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    k_markers = cv2.morphologyEx(glom_kmean_color_bin_mask, cv2.MORPH_CLOSE, kernel)
    k_markers = cv2.morphologyEx(k_markers, cv2.MORPH_OPEN, kernel)
    plt.imshow(k_markers, cmap="gray")
    plt.title("Opening and Closing Results")
    plt.savefig("open_close_kmean.jpg")
    plt.show()

    # apply distance transform to transformed mask
    dist_transform = cv2.distanceTransform(k_markers, cv2.DIST_C, 5)
    plt.imshow(dist_transform)
    plt.title("Distance Tranformation Results")
    plt.savefig("dist_transform.jpg")
    plt.show()

    # get local maxima from distance transform
    maxima = peak_local_max(dist_transform, min_distance=5)
    x = maxima[:,1] # cols coords
    y = maxima[:,0] # rows coords
    fig, ax = plt.subplots(figsize=(5, 5)) 
    ax.imshow(gray, cmap="gray")
    ax.plot(x, y, 'r.')
    ax.set_title('Peak Local Maxima Markers')
    plt.savefig("marker_coords2.jpg")
    plt.show()

    # create forground binary mask from local maxima coordinates and dilate so they are larger than one pixel
    row, col = gray.shape
    foreground = np.zeros([row,col], dtype=np.uint8)
    for i in range(len(x)):
        foreground[y[i]][x[i]] = 254
    dilation = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    foreground = cv2.dilate(foreground, dilation)

    ############################ reference for watershed and watershed preprocess: https://docs.opencv.org/4.x/d3/db4/tutorial_py_watershed.html
    # dilate background so that unknown portion of image can be extracted
    dilation = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    background = cv2.dilate(k_markers, dilation)

    # determine unknown region
    unknown = cv2.subtract(background,foreground)
   
    # apply connected components to foreground, add one to every value and set unknown to 0 so unknown is distict
    ret, markers = cv2.connectedComponents(foreground, connectivity=4)
    markers +=1
    markers[unknown == 255] = 0

    # save markers
    plt.imshow(markers)
    plt.title("Watershed Markers")
    plt.savefig("watershed_markers.jpg")
    plt.show()

    # apply watershed
    watershed = cv2.watershed(image, markers)
    plt.imshow(watershed)
    plt.title("Watershed Output")
    plt.savefig("watershed_output.jpg")
    plt.show()
    ############################

    # normalize watershed results to 0 to 255 8 bit 
    watershed = cv2.normalize(watershed, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # apply connected component labeling
    ret, labels, stats, centroids = cv2.connectedComponentsWithStats(watershed, connectivity=4)
    
    # get number and area information
    print("Number of cells %d" %len(stats)) #length of stats is number of counted components
    cell_areas = stats[2::,4] #exclude 0, 1 because that is the background, use column 4 of stats for cell area
    bins = 5
    plt.hist(stats[2::,4], bins=bins)
    plt.title("Cell Areas Histogram")
    plt.savefig("cell_area_hist.jpg")
    plt.show()

    ############################
    # Source for contouring code reference: https://www.geeksforgeeks.org/image-segmentation-with-watershed-algorithm-opencv-python/
    labels = np.unique(watershed) 
    cells = [] 
    for label in labels[3:]:   
        target = np.where(watershed == label, 255, 0).astype(np.uint8) 
        contours, hierarchy = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
        cells.append(contours[0]) 
    # Draw the outline 
    watershed_results = cv2.drawContours(image, cells, -1, color=(0, 255, 0), thickness=1) 
    ############################
    cv2.imshow("Watershed Results", watershed_results)
    cv2.imwrite("watershed_result_contours.jpg", watershed_results)
    cv2.waitKey(0)
    

if __name__ == "__main__":
    main()
