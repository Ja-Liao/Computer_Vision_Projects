import numpy as np
from numpy.linalg import inv, lstsq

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
    # get height and width of Image
    (height, width) = np.shape(I)
    X, Y = np.meshgrid(np.arange(height), np.arange(width)) # creates the coordinate matrices for each height and width
    
    # flatten the coordinate matrices into a 1D array used later for lstsq
    X_flat = np.ndarray.flatten(X)
    Y_flat = np.ndarray.flatten(Y)
    I_flat = np.ndarray.flatten(I)
    # print(X_flat)
    
    # stack the arrays and find least-squared solution
    # A = x^2 + y^2 + xy + x + y + [1]
    A = np.vstack([X_flat**2, Y_flat**2, X_flat*Y_flat, X_flat, Y_flat, np.ones(len(X_flat))]).T
    # find the best-fit coefficients for the hyperbolic paraboloid that describes the image patch
    # solve lstsq
    coefficients, _, _, _ = lstsq(A, I_flat) 
    
    # unpack the coefficients
    a, b, c, d, e, f = coefficients
    
    # [2a c; c 2b] [x y]^T = [-d -e]^T
    # solve for [x y]
    matrix_A = np.array([[2*a, c], [c, 2*b]])
    matrix_b = np.array([-d, -e])

    # find pt coordinate
    pt = inv(matrix_A).dot(matrix_b) # pt = [x y]
    # print(pt)
    
    # reshape pt into 2 by 1
    pt = pt.reshape((2,1))    
    
    #------------------

    correct = isinstance(pt, np.ndarray) and \
        pt.dtype == np.float64 and pt.shape == (2, 1)

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return pt