import numpy as np
from numpy.linalg import inv

def bilinear_interp(I, pt):
    """
    Performs bilinear interpolation for a given image point.

    Given the (x, y) location of a point in an input image, use the surrounding
    four pixels to conmpute the bilinearly-interpolated output pixel intensity.

    Note that images are (usually) integer-valued functions (in 2D), therefore
    the intensity value you return must be an integer (use round()).

    This function is for a *single* image band only - for RGB images, you will 
    need to call the function once for each colour channel.

    Parameters:
    -----------
    I   - Single-band (greyscale) intensity image, 8-bit np.array (i.e., uint8).
    pt  - 2x1 np.array of point in input image (x, y), with subpixel precision.

    Returns:
    --------
    b  - Interpolated brightness or intensity value (whole number >= 0).
    """
    #--- FILL ME IN ---

    if pt.shape != (2, 1):
        raise ValueError('Point size is incorrect.')

    x, y = pt[0], pt[1]
    x1, y1 = int(np.floor(x)), int(np.floor(y))
    
    x2, y2 = x1 + 1, y1 + 1
    # if x2 >= I.shape[0]:
    #     x2 = x
    # if y2 >= I.shape[1]:
    #     y2 = y
        
    top_left = I[y1,x1]
    top_right = I[y1, x2]
    bottom_left = I[y2, x1]
    bottom_right = I[y2, x2]
    
    I_top = top_left*(x2 - x) + top_right*(x - x1)
    I_bottom = bottom_left*(x2 - x) + bottom_right*(x - x1)
    
    b = I_top*(y2 - y) + I_bottom*(y - y1)
    
    #------------------

    return int(round(b[0]))

# Load input image, choose subpixel location.
# I  = imread('images/peppers_grey.png')
# pt = np.array([[142.45, 286.73]]).T  # (x, y), where x is first row.
# print(type(pt))

# b = bilinear_interp(I, pt)
# print(b)