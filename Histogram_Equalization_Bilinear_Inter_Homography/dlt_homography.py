import numpy as np
from numpy.linalg import inv, norm
from scipy.linalg import null_space

def dlt_homography(I1pts, I2pts):
    """
    Find perspective Homography between two images.

    Given 4 points from 2 separate images, compute the perspective homography
    (warp) between these points using the DLT algorithm.

    Parameters:
    ----------- 
    I1pts  - 2x4 np.array of points from Image 1 (each column is x, y).
    I2pts  - 2x4 np.array of points from Image 2 (in 1-to-1 correspondence).

    Returns:
    --------
    H  - 3x3 np.array of perspective homography (matrix map) between image coordinates.
    A  - 8x9 np.array of DLT matrix used to determine homography.
    """
    H = []
    A = []
    
    #--- FILL ME IN ---
    for i in range(I1pts.shape[1]):
        x,y = I1pts[0,i], I1pts[1,i]
        u,v = I2pts[0,i], I2pts[1,i]
        
        A.append([-x, -y, -1, 0, 0, 0, u*x, u*y, u])
        A.append([0, 0, 0, -x, -y, -1, v*x, v*y, v])
        
    A = np.array(A)
    
    h = null_space(A)[:, 0]
    
    H = h.reshape((3, 3))
    
    #normalized by bottom right element
    H = H / H[2,2]
    #------------------

    return H, A

# if __name__ == "__main__":
#     # Input point correspondences (4 points).
#     I1pts = np.array([[5, 220, 220,   5], \
#                       [1,   1, 411, 411]])
#     I2pts = np.array([[375, 420, 420, 450], \
#                       [ 20,  20, 300, 290]])

#     H, A = dlt_homography(I1pts, I2pts)
#     print(H)
#     print(A)