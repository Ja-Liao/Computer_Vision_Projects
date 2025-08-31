import numpy as np
from numpy.linalg import inv, lstsq
from scipy.linalg import null_space
from scipy.ndimage.filters import *
from matplotlib.path import Path

# You may add support functions here, if desired.

def saddle_point(I):
    """
    Locate saddle point in an image patch.

    The function identifies the subpixel centre of a cross-junction in the
    image patch I, by fitting a hyperbolic paraboloid to the patch, and then 
    finding the critical point of that paraboloid.

    Note that the location of 'pt' is relative to (-0.5, -0.5) at the upper
    left corner of the patch, i.e., the pixels are treated as covering an 
    area of one unit square.

    Parameters:
    -----------
    I  - Single-band (greyscale) image patch as np.array (e.g., uint8, float).

    Returns:
    --------
    pt  - 2x1 np.array (float64), subpixel location of saddle point in I (x, y).
    """
    #--- FILL ME IN ---
 
    # Code goes here
    (height, width) = np.shape(I)
    X, Y = np.meshgrid(np.arange(height), np.arange(width))
    
    X_flat = np.ndarray.flatten(X)
    Y_flat = np.ndarray.flatten(Y)
    I_flat = np.ndarray.flatten(I)
    
    A = np.vstack([X_flat**2, Y_flat**2, X_flat*Y_flat, X_flat, Y_flat, np.ones(len(X_flat))]).T
    coefficients, _, _, _ = lstsq(A, I_flat)
    a, b, c, d, e, f = coefficients
    
    matrix_A = np.array([[2*a, c], [c, 2*b]])
    matrix_b = np.array([-d, -e])
    
    pt = inv(matrix_A).dot(matrix_b)
    
    # pt = pt - 0.5
    pt = pt.reshape((2,1))    
    
    #------------------

    correct = isinstance(pt, np.ndarray) and \
        pt.dtype == np.float64 and pt.shape == (2, 1)

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return pt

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

def cross_junctions(I, bpoly, Wpts):
    """
    Find cross-junctions in image with subpixel accuracy.

    The function locates a series of cross-junction points on a planar 
    calibration target, where the target is bounded in the image by the 
    specified quadrilateral. The number of cross-junctions identified 
    should be equal to the number of world points.

    Note also that the world and image points must be in *correspondence*,
    that is, the first world point should map to the first image point, etc.

    Parameters:
    -----------
    I      - Single-band (greyscale) image as np.array (e.g., uint8, float).
    bpoly  - 2x4 np.array, bounding polygon (clockwise from upper left).
    Wpts   - 3xn np.array of world points (in 3D, on calibration target).

    Returns:
    --------
    Ipts  - 2xn np.array of cross-junctions (x, y), relative to the upper
            left corner of the target. The array must contain float64 values.
    """
    #--- FILL ME IN ---

    # Code goes here...
    n_pts = Wpts.shape[1]
    Ipts = np.zeros((2, n_pts), dtype = np.float64)

    # define the bounding box
    min_x, max_x = Wpts[0, :].min(), Wpts[0, :].max()
    min_y, max_y = Wpts[1, :].min(), Wpts[1, :].max()
    
    # define the calibration matrix
    box_diff = Wpts[0, 1] - Wpts[0,0] # size of chess box
    x_adj = np.array([-1.5, 1.5, 1.5, -1.5]) * box_diff
    y_adj = np.array([-1.1, -1.1, 1.1, 1.1]) * box_diff

    # establish a bounding box of Wpts
    img_box_base = np.array([min_x, max_x, max_x, min_x, min_y, min_y, max_y, max_y]).reshape(2, 4)
    img_box = img_box_base + np.array([x_adj, y_adj])
    
    # find homography
    H, _ = dlt_homography(img_box, bpoly)
    # print(H)
    # print(H.shape)

    # homogeneous pts
    Wpts_homogeneous = np.vstack([Wpts[:2, :], np.ones((1, n_pts))])  
    approx_Ipts = H.dot(Wpts_homogeneous)
    # normalize 
    approx_Ipts /= approx_Ipts[2, :]
        
    # iterate through each point
    for i in range(n_pts):
        x, y = int(approx_Ipts[0,i]), int(approx_Ipts[1, i])

        # use a patch size and find saddle_point within the patch
        patch_size = 15
        patch = I[y - patch_size: y + patch_size, x - patch_size: x + patch_size]
        # patch_smoothed = gaussian_filter(patch, sigma=1.0)
        subpixel_pt = saddle_point(patch)
    
        # calculate the coordinate of the junction
        x_new = x + subpixel_pt[0, 0] - patch_size
        y_new = y + subpixel_pt[1, 0] - patch_size
        
        # add solution to matrix
        Ipts[:, i] = [x_new, y_new]
    #------------------

    correct = isinstance(Ipts, np.ndarray) and \
        Ipts.dtype == np.float64 and Ipts.shape[0] == 2
        
    # print(Ipts)

    if not correct:
        raise TypeError("Wrong type or size returned!")


    # print(Ipts)
    return Ipts
