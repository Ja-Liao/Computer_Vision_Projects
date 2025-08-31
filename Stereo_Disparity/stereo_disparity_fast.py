import numpy as np
from scipy.ndimage.filters import *

def stereo_disparity_fast(Il, Ir, bbox, maxd):
    """
    Fast stereo correspondence algorithm.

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

    h, w = Il.shape  # Image dimensions
    Id = np.zeros((h, w))  # Disparity map initialization

    # Define the bounding box coordinates
    x_min, x_max = bbox[0]
    y_min, y_max = bbox[1]

    # Define the window size for matching
    window_size = 16
    half_window = window_size // 2
    
    # pad the image using half window
    Il_pad = np.pad(Il, half_window)
    Ir_pad = np.pad(Ir, half_window)
    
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
                
                # set disparity pixel to best_disparity                        
                Id[y, x] = best_disparity
    #------------------

    correct = isinstance(Id, np.ndarray) and Id.shape == Il.shape

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return Id