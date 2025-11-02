# ref https://github.com/Xian-Bei/CLUT & https://github.com/semchan/NLUT

import numpy as np
import math
import torch
import os

# Ref https://github.com/semchan/NLUT/blob/main/utils/LUT.py
def identity3d_tensor(dim):
    """
    Generates a 3D identity Look-Up Table (LUT).

    This function creates a 3D identity LUT, which is a tensor where the output
    color at each point `(r, g, b)` is simply `(r, g, b)`. This is often used as
    a starting point for color transformations.

    Args:
        dim (int): The dimension of the LUT. The resulting LUT will have a shape
            of `(dim, dim, dim)`.

    Returns:
        torch.Tensor: A 3D identity LUT of shape `(3, dim, dim, dim)`, where the
        first dimension corresponds to the RGB channels.
    """
    
    step = np.arange(0,dim)/(dim-1) # Double, so need to specify dtype # shape:(dim,)
    rgb = torch.tensor(step, dtype=torch.float32)# np to tensor (dim)
    LUT = torch.empty(3,dim,dim,dim)# tensor 
    LUT[0] = rgb.unsqueeze(0).unsqueeze(0).expand(dim, dim, dim) # r
    LUT[1] = rgb.unsqueeze(-1).unsqueeze(0).expand(dim, dim, dim) # g
    LUT[2] = rgb.unsqueeze(-1).unsqueeze(-1).expand(dim, dim, dim) # b
    return LUT

def identity2d_tensor(dim):
    """
    Generates a 2D identity Look-Up Table (LUT).

    This function creates a 2D identity LUT, which can be used for transformations
    in a 2D color space (e.g., hue and saturation).

    Args:
        dim (int): The dimension of the LUT.

    Returns:
        torch.Tensor: A 2D identity LUT of shape `(2, dim, dim)`.
    """
    # Double, so need to specify dtype
    step = torch.tensor(np.arange(0,dim)/(dim-1), dtype=torch.float32)
    hs = torch.empty(2,dim,dim)
    hs[0] = step.unsqueeze(0).repeat(dim, 1) # r # (dim)>(1,dim)>(dim,dim)
    hs[1] = step.unsqueeze(1).repeat(1, dim) # g
    return hs
    
def identity1d_tensor(dim):
    """
    Generates a 1D identity Look-Up Table (LUT).

    This function creates a 1D identity LUT, suitable for single-channel color
    transformations such as brightness or contrast adjustments.

    Args:
        dim (int): The dimension of the LUT.

    Returns:
        torch.Tensor: A 1D identity LUT of shape `(1, dim)`.
    """
    step = np.arange(0,dim)/(dim-1) # Double, so need to specify dtype
    return torch.tensor(step, dtype=torch.float32).unsqueeze(0)

def read_3dlut_from_file(file_name, return_type="tensor"):
    """
    Reads a 3D LUT from a .cube file.

    This function parses a .cube file, which is a common format for storing 3D
    LUTs, and loads the color data into either a NumPy array or a PyTorch tensor.

    Args:
        file_name (str): The path to the .cube file.
        return_type (str, optional): The desired return type. Can be "tensor"
            or "np". Defaults to "tensor".

    Returns:
        torch.Tensor or np.ndarray: The 3D LUT, with a shape of
        `(3, dim, dim, dim)`. The dimensions correspond to `(channel, B, G, R)`.

    Raises:
        ValueError: If `return_type` is not "tensor" or "np".
    """

    file = open(file_name, 'r')
    lines = file.readlines()
    start, end = 0, 0 # 从cube文件读取时
    for i in range(len(lines)):
        if lines[i][0].isdigit() or lines[i].startswith("-"):
            start = i
            break
    for i in range(len(lines)-1,start,-1):
        if lines[i][0].isdigit() or lines[i].startswith("-"):
            end = i
            break
    lines = lines[start: end+1]
    if len(lines) == 262144:
        dim = 64
    elif len(lines) == 35937:
        dim = 33
    else:
        dim = int(np.round(math.pow(len(lines), 1/3)))
    print("dim = ", dim)
    buffer = np.zeros((3,dim,dim,dim), dtype=np.float32)
    # The format of the LUT is cbgr, where c is rgb
    # In the lut file, each line is rgb in order
    # r is the fastest changing, b is the slowest
    # When filling, k is the fastest changing and is filled in the last position
    for i in range(0,dim):# b
        for j in range(0,dim):# g
            for k in range(0,dim):# r
                n = i * dim*dim + j * dim + k
                x = lines[n].split()
                buffer[0,i,j,k] = float(x[0])# r
                buffer[1,i,j,k] = float(x[1])# g
                buffer[2,i,j,k] = float(x[2])# b

    if return_type in["numpy", "np"]:
        return buffer
    elif return_type in["tensor", "ts"]:
        return torch.from_numpy(buffer)
        # buffer = torch.zeros(3,dim,dim,dim) # using torch directly is too slow, it's better to read into np and then convert to torch
    else:
        raise ValueError("return_type should be np or ts")
    
def save_3dlut_to_file(lut, file_path,name="Test"):
    """
    Saves a 3D LUT to a .cube file.

    This function takes a 3D LUT and writes it to a file in the .cube format,
    which is widely supported by video and image editing software.

    Args:
        lut (torch.Tensor): The 3D LUT to be saved, with a shape of
            `(3, dim, dim, dim)`.
        file_path (str): The directory where the file will be saved.
        name (str, optional): The name of the LUT, which will be used as the
            filename (with a .CUBE extension). Defaults to "Test".
    """
    assert lut.shape[2] == lut.shape[1]
    assert lut.shape[2] == lut.shape[3]

    dim = lut.shape[1]
    if not os.path.exists(file_path):
        os.makedirs(file_path,exist_ok=True)

    path = os.path.join(file_path,name+".CUBE")

    with open(path, 'w') as f:
        f.write(f'TITLE "{name}" \n \n')
        f.write("#LUT size \n")
        f.write(f"LUT_3D_SIZE {dim} \n\n")
        f.write('DOMAIN_MIN 0.0 0.0 0.0 \n')
        f.write('DOMAIN_MAX 1.0 1.0 1.0 \n\n')
        f.write('#data point \n')

        for i in range(lut.shape[1]):#b
            for j in range(lut.shape[2]):#g
                for k in range(lut.shape[3]): #r
                    f.write('{:.6f}  {:.6f}  {:.6f}\n'.format(
                        lut[0, i, j, k], lut[1, i, j, k], lut[2, i, j, k]))


# Vis
import matplotlib.pyplot as plt
from plotly.subplots import make_subplots
import plotly.graph_objects as go

def vis_3dlut_ploty(lut):
    """
    Visualizes a 3D LUT using Plotly.

    This function creates a 3D scatter plot of the LUT's color mappings,
    comparing the identity LUT with the transformed LUT.

    Args:
        lut (torch.Tensor): The 3D LUT to be visualized, with a shape of
            `(3, dim, dim, dim)`.
    """
    dim = lut.shape[1]

    idt = identity3d_tensor(dim)

    x, y, z = np.arange(0,dim), np.arange(0,dim), np.arange(0,dim)
    xx, yy, zz = np.meshgrid(x, y, z)
    coords = np.array((xx.ravel(), yy.ravel(), zz.ravel())).T

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]])

    fig.add_trace(
    go.Scatter3d(x=coords[:, 2],
                 y=coords[:, 0],
                 z=coords[:, 1],
                 mode='markers',
                 marker=dict(
                    color=idt.reshape(3,-1).transpose(0,1),
                    opacity=0.5,
                 )),
    row=1, col=1
    )   

    lut = lut.reshape(3,-1).transpose(0,1)

    fig.add_trace(
        go.Scatter3d(x=lut[:, 0],
                    y=lut[:, 1],
                    z=lut[:, 2],
                    mode='markers',
                    marker=dict(
                        color=idt.reshape(3,-1).transpose(0,1),
                        opacity=0.5,
                    )),
        row=1, col=2
    )

def draw_3d(lut, title=None, point_size=30,ax=None):
    """
    Draws a 3D scatter plot of a LUT using Matplotlib.

    This function visualizes the color transformations of a 3D LUT by plotting
    each point of the LUT in a 3D RGB space.

    Args:
        lut (torch.Tensor or np.ndarray): The 3D LUT to be drawn, with a shape
            of `(3, dim, dim, dim)`.
        title (str, optional): The title for the plot. Defaults to `None`.
        point_size (int, optional): The size of the points in the scatter plot.
            Defaults to 30.
        ax (matplotlib.axes.Axes, optional): An existing Matplotlib axes object
            to draw on. If `None`, a new subplot is created. Defaults to `None`.
    """
    if len(lut.shape) == 5:
        lut = lut.squeeze()
    if isinstance(lut, torch.Tensor):
        lut = lut.cpu().numpy()
    
    assert len(lut.shape)==4
    assert lut.shape[0]==3

    dim = lut.shape[1]

    lut = lut.clip(0,1) #[c,b,g,r] [3,dim,dim,dim]

    # lut = lut.reshape(3,-1).transpose(1,0)
    lut_ = lut.reshape(3,-1).T # [N,3]

    if ax is None:
        ax = plt.subplot(111, projection='3d')
    
    ax.set_title(title)

    # ax.set_xlabel('R')
    # ax.set_ylabel('G')
    # ax.set_zlabel("B")

    ax.scatter(lut_[:,0], lut_[:,1], lut_[:,2], c=lut_, s=point_size)

# Tri linear
import torch.nn.functional as F

def trilinear(img,LUT,mode='bilinear',padding_mode='border',align_corners=False):
    """
    Performs trilinear interpolation on an image using a 3D LUT.

    This function applies a 3D color lookup table to an image by using trilinear
    interpolation. This is a common technique for color grading and correction.

    Args:
        img (torch.Tensor): The input image tensor of shape `(N, H, W, C)`, where
            `C` is 3. The values should be normalized to the range `[-1, 1]`.
        LUT (torch.Tensor): The 3D lookup table of shape `(N, 3, dim, dim, dim)`.
        mode (str, optional): The interpolation mode. Defaults to 'bilinear'.
        padding_mode (str, optional): The padding mode for out-of-bounds pixels.
            Defaults to 'border'.
        align_corners (bool, optional): Whether to align the corners of the
            sampling grid. Defaults to `False`.

    Returns:
        torch.Tensor: The color-transformed image of shape `(N, C, H, W)`.
    """

    assert (len(img.shape)==4)
    assert (img.shape[-1]==3) # C=3
    assert (len(LUT.shape)==5)  # [N,3,B_dim,G_dim,R_dim] [N,C,D,H,W]
    
    # grid_sample expects NxDxHxWx3 (1x1xHxWx3)
    grid = img[:,None] # [N,H,W,C] > [N,D,H,W,C] ~ [N,1,H,W,3]

    # grid sample
    result = F.grid_sample(LUT, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners) # output is [N,C,D,H,W] N:batch size C color D=1 H,W image size

    out_image = result.squeeze(dim=2) #[N,C,D,H,W] > [N,C,H,W] N may equal 1
    
    # if len(out_image.shape) ==3:
    #     out_image = out_image.permute(1,2,0)
    # else:
    #     out_image = out_image.permute(0,2,3,1)

    return out_image