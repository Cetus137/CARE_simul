from aicsimageio import AICSImage
import dask.array as da
import numpy as np
import tifffile as tiff


def load_czi_image(czi_path) :
    """
    Load CZI image using AICSImageIO as a Dask array for out-of-memory processing.

    Parameters:
    -----------
    czi_path : str
        Path to the CZI file

    Returns:
    --------
    Tuple[da.Array, dict]
        Dask array with shape (C, 1, Z, Y, X) and metadata dictionary
    """

    # Load image with AICSImageIO
    img = AICSImage(czi_path)

    # Get Dask array - this doesn't load the full image into memory
    dask_array = img.dask_data

    # Get metadata
    metadata = {
        'original_shape': dask_array.shape,
        'dtype': dask_array.dtype,
        'physical_pixel_sizes': img.physical_pixel_sizes,
        'channel_names': img.channel_names,
        'dims': img.dims,
        'size_gb': dask_array.nbytes / (1024**3)
    }
    print(metadata)
    return dask_array, metadata

def save_czi_image_as_tif(dask_array, save_path, T , C):
    """
    Save Dask array as CZI file using AICSImageIO.

    Parameters:
    -----------
    dask_array : da.Array
        Dask array to be saved.
    save_path : str
        Path to save the CZI file.
    metadata : dict
        Metadata dictionary for the image.
    """
    # Convert Dask array to NumPy array (this may require sufficient memory)
    numpy_array = dask_array[T , C, ...]
    print(numpy_array.shape)
    numpy_array = numpy_array.compute()

    # Save as CZI
    print('computed and now saving')
    tiff.imwrite(save_path, numpy_array.astype(np.float32))
    print(f"Image saved to {save_path}")
    return


if __name__ == "__main__":
    path = r'/Volumes/RFS/Tissue_analysis/Lattice data_deskewed/2024-11-21_mouse_LNs_lifeact_aCD3_B220/RAW/b2-2a_2c_pos6-01_deskew_cgt.czi'
    dask_array, metadata = load_czi_image(path)
    print(f"Image shape: {dask_array.shape}")
    save_czi_image_as_tif(dask_array, r'/Users/ewheeler/CARE_simul/data/b2-2a_2c_pos6-01_deskew_cgt_T0_C1.tif', T=0, C=1)