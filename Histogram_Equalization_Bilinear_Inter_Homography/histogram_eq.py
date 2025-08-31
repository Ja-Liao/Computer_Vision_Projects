import numpy as np

def histogram_eq(I):
    """
    Histogram equalization for greyscale image.

    Perform histogram equalization on the 8-bit greyscale intensity image I
    to produce a contrast-enhanced image J. Full details of the algorithm are
    provided in the Szeliski text.

    Parameters:
    -----------
    I  - Single-band (greyscale) intensity image, 8-bit np.array (i.e., uint8).

    Returns:
    --------
    J  - Contrast-enhanced greyscale intensity image, 8-bit np.array (i.e., uint8).
    """
    #--- FILL ME IN ---

    # Verify I is grayscale.
    if I.dtype != np.uint8:
        raise ValueError('Incorrect image format!')
    
    hist, bins = np.histogram(I.flatten(), 256, [0,256])
    
    cdf = hist.cumsum()
    J = np.zeros(I.shape)
    
    pdf = hist / np.sum(hist)
    cdf = np.cumsum(pdf)
    c = np.round(255*cdf).astype('uint8')
    
    for i in range(0, I.shape[0]):
        J[i] = c[I[i]]
    
    J = np.uint8(J)

    #------------------

    return J

# I = imread("images/uoft_soldiers_tower_light.png")
# J = histogram_eq(I)

# plt.imshow(I, cmap = "gray", vmin = 0, vmax = 255)
# plt.show()
# plt.imshow(J, cmap = "gray", vmin = 0, vmax = 255)
# plt.show()