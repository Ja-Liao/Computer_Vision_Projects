import numpy as np
from scipy.ndimage.filters import *

def stereo_disparity_best(Il, Ir, bbox, maxd):
    """
    Best stereo correspondence algorithm.

    This function computes a stereo disparity image from left stereo 
    image Il and right stereo image Ir. Only disparity values within
    the bounding box region (inclusive) are evaluated.

    Parameters:
    -----------
    Il    - Left stereo image, m x n pixel np.array, greyscale.
    Ir    - Right stereo image, m x n pixel np.array, greyscale.
    bbox  - 2x2 np.array, bounding box, relative to left image, from top left
            corner to bottom right corner (inclusive). (x, y) in columns.
    maxd  - Integer, maximum disparity value; disparities must be within zero
            to maxd inclusive (i.e., don't search beyond maxd).

    Returns:
    --------
    Id  - Disparity image (map) as np.array, same size as Il.
    """
    # Hints:
    #
    #  - Loop over each image row, computing the local similarity measure, then
    #    aggregate. At the border, you may replicate edge pixels, or just avoid
    #    using values outside of the image.
    #
    #  - You may hard-code any parameters you require in this function.
    #
    #  - Use whatever window size you think might be suitable.
    #
    #  - Optimize for runtime AND for clarity.

    #--- FILL ME IN ---
    """
    This algorithm builds on stereo_disparity_fast while employing the use of the sobel filter, median filter and 
    percentile filter to improve accuracy. The filter parameters are tuned to optimize performance. 
    
    Sobel filters are used prior to calculating SAD (sum of absolute difference) scores to improves edges and feature
    distinctions for the images. Median filter and percentile filter are applied to the disparity image that aims
    at reducing noise while preserving edges. The combination of median filter and percentile filter seems to do better than a single median
    filter or a single percentile filter, producing a lower RMS error while percentage bad remains similar. 
    
    Another potential way to improve the accuracy is use Normalized Cross-Correlation (NCC) instead of SAD. It seems to 
    achieve similar level of performance with SAD without applying filters but NCC was not used due to longer runtimes. 
    """
    h, w = Il.shape  # Image dimensions
    Id = np.zeros((h, w))  # Disparity map initialization

    # Define the bounding box coordinates
    x_min, x_max = bbox[0]
    y_min, y_max = bbox[1]

    # Define the window size for matching
    window_size = 8
    half_window = window_size // 2
    
    # pad the image using half window
    Il_pad = np.pad(Il, half_window)
    Ir_pad = np.pad(Ir, half_window)
    
    # added sobel filter to padded image
    Il_pad = sobel(Il_pad)
    Ir_pad = sobel(Ir_pad)
    
    # loop over height and width of the image
    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            # set baseline variable to compare to
            min_sad = 1000000000        
            best_disparity = np.zeros(h)
                
            # search until maxd
            for d in range(maxd + 1):
                if x - d >= 0:
                    # calculate sum of absolute difference score (sad) and compare with baseline variable
                    sad = np.sum(np.abs(Il_pad[y:y + window_size, x:x + window_size] - Ir_pad[y:y + window_size, x - d:x - d + window_size]))
                    if sad < min_sad:
                        min_sad = sad
                        best_disparity = d
                                        
                Id[y, x] = best_disparity
        
    # adding an median filter and percentile filter, filter size are calibrated to improve accuracy        
    Id = median_filter(Id, 10)
    Id = percentile_filter(Id, percentile=50, size=15)
    
    ''' Implementation of NCC algorithm
    # loop over pixels in the bounding box
    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            # initialize ncc score
            best_ncc = -1  
            best_disparity = 0

            # extract the left image patch
            Il_patch = Il_pad[y:y + window_size, x:x + window_size]
            Il_mean = np.mean(Il_patch)
            Il_norm = Il_patch - Il_mean  # Normalize the patch

            # loop over disparities
            for d in range(maxd + 1):
                if x - d < 0:
                    continue 

                # extract the right image patch
                Ir_patch = Ir_pad[y:y + window_size, x - d:x - d + window_size]
                Ir_mean = np.mean(Ir_patch)
                Ir_norm = Ir_patch - Ir_mean

                # compute NCC score
                numerator = np.sum(Il_norm * Ir_norm)
                denominator = np.sqrt(np.sum(Il_norm ** 2) * np.sum(Ir_norm ** 2) + 1e-5)
                ncc_score = numerator / denominator

                # check NCC score
                if ncc_score > best_ncc:
                    best_ncc = ncc_score
                    best_disparity = d

            Id[y, x] = best_disparity
    '''
    #------------------

    correct = isinstance(Id, np.ndarray) and Id.shape == Il.shape

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return Id