import numpy as np
from numpy.linalg import inv

import numpy as np

import numpy as np

def dcm_from_rpy(rpy):
    """
    Rotation matrix from roll, pitch, yaw Euler angles.

    The function produces a 3x3 orthonormal rotation matrix R
    from the vector rpy containing roll angle r, pitch angle p, and yaw angle
    y.  All angles are specified in radians.  We use the aerospace convention
    here (see descriptions below).  Note that roll, pitch and yaw angles are
    also often denoted by phi, theta, and psi (respectively).

    The angles are applied in the following order:

     1.  Yaw   -> by angle 'y' in the local (body-attached) frame.
     2.  Pitch -> by angle 'p' in the local frame.
     3.  Roll  -> by angle 'r' in the local frame.  

    Note that this is exactly equivalent to the following fixed-axis
    sequence:

     1.  Roll  -> by angle 'r' in the fixed frame.
     2.  Pitch -> by angle 'p' in the fixed frame.
     3.  Yaw   -> by angle 'y' in the fixed frame.

    Parameters:
    -----------
    rpy  - 3x1 np.array of roll, pitch, yaw Euler angles.

    Returns:
    --------
    R  - 3x3 np.array, orthonormal rotation matrix.
    """
    cr = np.cos(rpy[0]).item()
    sr = np.sin(rpy[0]).item()
    cp = np.cos(rpy[1]).item()
    sp = np.sin(rpy[1]).item()
    cy = np.cos(rpy[2]).item()
    sy = np.sin(rpy[2]).item()

    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                     [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [  -sp,            cp*sr,            cp*cr]])

def rpy_from_dcm(R):
    """
    Roll, pitch, yaw Euler angles from rotation matrix.

    The function computes roll, pitch and yaw angles from the
    rotation matrix R. The pitch angle p is constrained to the range
    (-pi/2, pi/2].  The returned angles are in radians.

    Inputs:
    -------
    R  - 3x3 orthonormal rotation matrix.

    Returns:
    --------
    rpy  - 3x1 np.array of roll, pitch, yaw Euler angles.
    """
    rpy = np.zeros((3, 1))

    # Roll.
    rpy[0] = np.arctan2(R[2, 1], R[2, 2])

    # Pitch.
    sp = -R[2, 0]
    cp = np.sqrt(R[0, 0]*R[0, 0] + R[1, 0]*R[1, 0])

    if np.abs(cp) > 1e-15:
      rpy[1] = np.arctan2(sp, cp)
    else:
      # Gimbal lock...
      rpy[1] = np.pi/2
  
      if sp < 0:
        rpy[1] = -rpy[1]

    # Yaw.
    rpy[2] = np.arctan2(R[1, 0], R[0, 0])

    return rpy

def find_jacobian(K, Twc, Wpt):
    """
    Determine the Jacobian for NLS camera pose optimization.

    The function computes the Jacobian of an image plane point with respect
    to the current camera pose estimate, given a landmark point. The 
    projection model is the simple pinhole model.

    Note that the homogeneous transformation matrix provided defines the
    transformation from the *camera frame* to the *world frame* (to 
    project into the image, you would need to invert this matrix).

    Parameters:
    -----------
    K    - 3x3 np.array, camera intrinsic calibration matrix.
    Twc  - 4x4 np.array, homogenous pose matrix, current guess for camera pose. 
    Wpt  - 3x1 world point on calibration target (one of n).

    Returns:
    --------
    J  - 2x6 np.array, Jacobian matrix (columns are tx, ty, tz, r, p, q).
         The Jacobian must contain float64 values.
    """
    #--- FILL ME IN ---
 
    # Code goes here...
    
    # find Tcw and rotation and translation matrices
    R = Twc[:3, :3]
    t = Twc[:3,3][:, np.newaxis]
    # print(t)
    
    # calculate camera_pt and translation from wpt
    x = Wpt - t
    camera_pt = R.T @ (x)
    
    # create Jacobian matrix
    J = np.zeros((2, 6))
    
    # find roll, pitch and yaw 
    roll, pitch, yaw = (rpy_from_dcm(R).reshape(3))[0], (rpy_from_dcm(R).reshape(3))[1], (rpy_from_dcm(R).reshape(3))[2]
    
    # calculate the partial derivative of r, p, y
    p_roll = dcm_from_rpy([roll, 0, 0])
    p_pitch = dcm_from_rpy([0, pitch, 0])
    p_yaw = dcm_from_rpy([0, 0, yaw])
    
    # define the skew symmetric matrix
    s_roll = np.array([[0, 0, 0], 
                       [0, 0, -1], 
                       [0, 1, 0]])
    s_pitch = np.array([[0, 0, 1], 
                        [0, 0, 0], 
                        [-1, 0, 0]])
    s_yaw = np.array([[0, -1, 0], 
                      [1, 0, 0], 
                      [0, 0, 0]])
    
    # compute the derivative wrt roll, pitch and yaw
    d_roll = p_yaw @ p_pitch @ s_roll @ p_roll
    d_pitch = p_yaw @ s_pitch @ p_pitch @ p_roll
    d_yaw = s_yaw @ p_yaw @ p_pitch @ p_roll
    
    # compute the jacobian and normalize 
    for i in range(2):
        # wrt to x, y, and z coordinates, 3D position and normalize
        J[i][0] = -K[i,i] * (R[0][i] * camera_pt[2] - camera_pt[i] * R[0][2]) / (camera_pt[2]**2)
        J[i][1] = -K[i,i] * (R[1][i] * camera_pt[2] - camera_pt[i] * R[1][2]) / (camera_pt[2]**2)
        J[i][2] = -K[i,i] * (R[2][i] * camera_pt[2] - camera_pt[i] * R[2][2]) / (camera_pt[2]**2)
        
        # wrt to roll, pitch, and yaw, camera rotation and normalize
        J[i][3] = K[i,i] * ((d_roll.T @ x)[i] * camera_pt[2] - camera_pt[i] * (d_roll.T @ x)[2]) / (camera_pt[2] ** 2)
        J[i][4] = K[i,i] * ((d_pitch.T @ x)[i] * camera_pt[2] - camera_pt[i] * (d_pitch.T @ x)[2]) / (camera_pt[2] ** 2)
        J[i][5] = K[i,i] * ((d_yaw.T @ x)[i] * camera_pt[2] - camera_pt[i] * (d_yaw.T @ x)[2]) / (camera_pt[2] ** 2)
        
    #------------------
 
    correct = isinstance(J, np.ndarray) and \
        J.dtype == np.float64 and J.shape == (2, 6)

    if not correct:
        raise TypeError("Wrong type or size returned!")

    return J