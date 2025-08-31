import numpy as np

def ibvs_jacobian(K, pt, z):
    """
    Determine the Jacobian for IBVS.

    The function computes the Jacobian for image-based visual servoing,
    given the camera matrix K, an image plane point, and the estimated
    depth of the point. The x and y focal lengths in K are guaranteed 
    to be identical.

    Parameters:
    -----------
    K  - 3x3 np.array, camera intrinsic calibration matrix.
    pt - 2x1 np.array, image plane point. 
    z  - Scalar depth value (estimated).

    Returns:
    --------
    J  - 2x6 np.array, Jacobian. The matrix must contain float64 values.
    """

    #--- FILL ME IN ---
    # find x and y from pt
    x = pt[0, 0] - K[0,2]
    y = pt[1, 0] - K[1,2]
    
    # extract focal pt from camera intrinsic matrix K
    f = K[0,0]
    
    # equation for jacobian, Eqn 15.9 from textbook, x = u_hat, y = v_hat
    J = np.array([[-f/z, 0, x/z, x*y/f, -(f**2 + x**2)/f, y],
         [0, -f/z, y/z, (f**2 + y**2)/f, -x*y/f, -x]], dtype = np.float64)    
    #------------------

    correct = isinstance(J, np.ndarray) and \
        J.dtype == np.float64 and J.shape == (2, 6)

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return J