# Billboard hack script file.
import numpy as np
from matplotlib.path import Path
from imageio import imread, imwrite

from dlt_homography import dlt_homography
from bilinear_interp import bilinear_interp
from histogram_eq import histogram_eq

import matplotlib.pyplot as plt

def billboard_hack():
    """
    Hack and replace the billboard!

    Parameters:
    ----------- 

    Returns:
    --------
    Ihack  - Hacked RGB intensity image, 8-bit np.array (i.e., uint8).
    """
    # Bounding box in Y & D Square image - use if you find useful.
    bbox = np.array([[404, 490, 404, 490], [38,  38, 354, 354]])

    # Point correspondences.
    Iyd_pts = np.array([[416, 485, 488, 410], 
                        [40,  61, 353, 349]])
    Ist_pts = np.array([[2, 218, 218, 2], 
                        [2, 2, 409, 409]])

    # Iyd = imread('images/yonge_dundas_square.jpg')
    # Ist = imread('images/uoft_soldiers_tower_light.png')
    
    Iyd = imread('../images/yonge_dundas_square.jpg')
    Ist = imread('../images/uoft_soldiers_tower_light.png')

    Ihack = np.asarray(Iyd)
    Ist = np.asarray(Ist)

    #--- FILL ME IN ---
    # Let's do the histogram equalization first.

    # Compute the perspective homography we need...
    Ist_eq = histogram_eq(Ist)
    H, A = dlt_homography(Iyd_pts, Ist_pts)
    
    billboard_path = Path(Iyd_pts.T)
    
    # Main 'for' loop to do the warp and insertion - 
    # this could be vectorized to be faster if needed!

    # You may wish to make use of the contains_points() method
    # available in the matplotlib.path.Path class!
    
    x_range = np.arange(np.min(bbox[0]), np.max(bbox[0]) + 1)
    y_range = np.arange(np.min(bbox[1]), np.max(bbox[1]) + 1)
    
    for y in y_range:
        for x in x_range:
            if billboard_path.contains_point([x,y]):
                warp_point = np.dot(H, [x, y, 1])
                warp_point /= warp_point[2]
                
                if 0 <= warp_point[0] < Ist_eq.shape[1] and 0 <= warp_point[1] < Ist_eq.shape[0]:
                    pixel_value = bilinear_interp(Ist_eq, warp_point[:2].reshape([1,2]).T)
                    Ihack[y, x] = pixel_value

    #------------------

    # Visualize the result, if desired...
    # plt.imshow(Ihack)
    # plt.show()
    # imwrite('billboard_hacked.png', Ihack);

    return Ihack

# if __name__ == "__main__":
#     billboard_hack() 
