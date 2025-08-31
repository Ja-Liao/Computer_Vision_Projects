import numpy as np
from numpy.linalg import inv
from ibvs_jacobian import ibvs_jacobian

def ibvs_controller(K, pts_des, pts_obs, zs, gain):
    """
    A simple proportional controller for IBVS.

    Implementation of a simple proportional controller for image-based
    visual servoing. The error is the difference between the desired and
    observed image plane points. Note that the number of points, n, may
    be greater than three. The x and y focal lengths in K are guaranteed 
    to be identical.

    Parameters:
    -----------
    K       - 3x3 np.array, camera intrinsic calibration matrix.
    pts_des - 2xn np.array, desired (target) image plane points.
    pts_obs - 2xn np.array, observed (current) image plane points.
    zs      - nx0 np.array, points depth values (may be estimated).
    gain    - Controller gain (lambda).

    Returns:
    --------
    v  - 6x1 np.array, desired tx, ty, tz, wx, wy, wz camera velocities.
    """
    v = np.zeros((6, 1))

    #--- FILL ME IN ---
    # find number of points
    n = pts_obs.shape[1]
    # initialize Jacobian matrix
    J = np.zeros((2*n, 6))
    
    # find error 
    error = (pts_des - pts_obs).flatten('F')
    
    # loop through pts to find the stacked jacobian matrix
    for i in range(n):
        J[2*i:2*i + 2, :] = ibvs_jacobian(K, pts_obs[:, i].reshape(-1,1), zs[i])
    
    # proportional gain
    p = error * gain
    
    
    epsilon = 0.0001
    # compute J pseudo-inverse
    J_pinv = inv(J.T @ J) @ J.T
    # J_pinv = inv(J.T @ J + epsilon * np.eye(J.shape[1])) @ J.T
    
    # find v
    v = J_pinv @ p
    v = v.reshape((6,1)).astype(np.float64)
    #------------------

    correct = isinstance(v, np.ndarray) and \
        v.dtype == np.float64 and v.shape == (6, 1)

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return v