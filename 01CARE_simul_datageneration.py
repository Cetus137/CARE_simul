import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile as tiff
import matplotlib.pyplot as plt
from skimage import exposure, img_as_float

def perlin2_fast(shape=(256,256), scale=50, octaves=4, persistence=0.5, lacunarity=2.0, seed=None):
    from noise import pnoise2
    if seed is None:
        seed = np.random.randint(0, 100)
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    xf = x / scale
    yf = y / scale
    noise = np.vectorize(lambda xx, yy: pnoise2(xx, yy,
                                               octaves=octaves,
                                               persistence=persistence,
                                               lacunarity=lacunarity,
                                               repeatx=1024,
                                               repeaty=1024,
                                               base=seed))(xf, yf)
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
    return noise.astype(np.float32)


def equalise_histograms(target , source):
    """
    Adjust the pixel values of a grayscale image such that its histogram matches that of a target image.
    Parameters:
    target (numpy.ndarray): The target image whose histogram is to be matched.
    source (numpy.ndarray): The source image to be adjusted.
    Returns:
    numpy.ndarray: The adjusted source image with histogram matched to the target.
    """
    # Histogram match
    matched = exposure.match_histograms(source, target, channel_axis=None)
    return matched

def simulate_degradation(image, depth_image, sigma_xy , perlin_scale):
    """
    Simulate image degradation by applying Gaussian blur and Poisson noise.
    Parameters:
    image (numpy.ndarray): The input 3D image to be degraded.
    sigma_xy (float): Standard deviation for Gaussian blur in the XY plane.
    sigma_z (float): Standard deviation for Gaussian blur in the Z direction.
    poisson_scale (float): Scale factor for Poisson noise.
    Returns:
    numpy.ndarray: The degraded image.
    """

    image_min = np.min(image)
    image_max = np.max(image)
    image = (image - image_min) / (image_max - image_min)

    depth_image_min = np.min(depth_image)
    depth_image_max = np.max(depth_image)
    depth_image = (depth_image - depth_image_min) / (depth_image_max - depth_image_min)

    # Apply Gaussian blur
    blurred_image = gaussian_filter(image, sigma=(sigma_xy, sigma_xy))


    #Perlin noise
    perlin_noise = perlin2_fast(shape=blurred_image.shape, scale=perlin_scale, octaves=6, persistence=0.5, lacunarity=2.0) 

    # Add Poisson noise
    poisson_noise = np.random.normal(size=blurred_image.shape , scale=0.02)

    noisy_image = blurred_image + perlin_noise * 0.2 + poisson_noise 
    noisy_image = np.clip(noisy_image, 0, 1)

    matched_image = equalise_histograms(depth_image, noisy_image)

    return matched_image

if __name__ == "__main__":
    path = r'/Users/ewheeler/CARE_simul/data/frame_0000_depth_25.tif'
    depth_path = r'/Users/ewheeler/CARE_simul/data/frame_0000_depth_109.tif'
    image = tiff.imread(path)
    depth_image = tiff.imread(depth_path)
    degraded_image = simulate_degradation(image, depth_image, sigma_xy=2,perlin_scale=30)

    tiff.imwrite(r'/Users/ewheeler/CARE_simul/data/degraded_frame_0000_depth_25.tif', degraded_image.astype(np.float32))