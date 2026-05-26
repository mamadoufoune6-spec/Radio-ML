from astropy.io import fits
import numpy as np
import torch

def load_cube(path):
    data = fits.getdata(path)
    data = np.squeeze(data)
    data= np.nan_to_num(data)

    print("before", data.shape)
    if data.ndim ==3 and data.shape[-1]>data.shape[0]:
       np.moveaxis(data,-1,0)
    print("After", data.shape)
    data = data.astype(np.float32)
    if not data.dtype.isnative:
        data = data.byteswap().newbyteorder()
    data = np.ascontiguousarray(data.astype(np.float32))
    
    data = (data - data.mean())/((data.std() + 1e-6))
    cube = torch.from_numpy(data).float()
    print("raw numpy shape", data.shape)
    print("Final tensor shape", cube.shape)
    return cube
