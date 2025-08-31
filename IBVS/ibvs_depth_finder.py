import numpy as np
from numpy.linalg import inv
from ibvs_jacobian import ibvs_jacobian

def ibvs_depth_finder(K, pts_obs, pts_prev, v_cam):
    """
    Compute estimated 

    The function computes the Jacobian for image-based visual servoing,
    given the camera matrix K, an image plane point, and the estimated
    depth of the point. The x and y focal lengths in K are guaranteed 
    to be identical.

    Parameters:
    -----------
    K        - 3x3 np.array, camera intrinsic calibration matrix.
    pts_obs  - 2xn np.array, observed (current) image plane points.
    pts_prev - 2xn np.array, observed (previous) image plane points.
    v_cam    - 6x1 np.array, camera velocity (last commmanded).

    Returns:
    --------
    zs_est - nx0 np.array, updated, estimated depth values for each point.
    """
    n = pts_obs.shape[1]
    J = np.zeros((2*n, 6))
    zs_est = np.zeros(n)

    #--- FILL ME IN ---
    # find image feature velocity
    pts_dot = pts_obs - pts_prev  
    
    for i in range(n):        
        # compute the jacobian for each point
        J_i = ibvs_jacobian(K, pts_obs[:, i].reshape(-1,1), 1)
        
        # find J_t and compute the matrix A by multiplying J_t with camera velocity
        A = J_i[:, 0:3] @ v_cam[0:3]
        
        # compute the b matrix by using image feature velocity and J_w with camera velocity 
        b = pts_dot[:, i].reshape(-1, 1) - J_i[:, 3:6] @ v_cam[3:6]
        
        # solve for Ax = b where x is theta
        theta = np.linalg.lstsq(A, b, rcond = None)
        # depth = 1/z
        zs_est[i] = 1 / theta[0]
    
    # reshape and dimension check
    zs_est = np.array(zs_est, dtype=np.float64).reshape(n)
    #------------------
    correct = isinstance(zs_est, np.ndarray) and \
        zs_est.dtype == np.float64 and zs_est.shape == (n,)

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return zs_est