import argparse
import types

__all__=[
    'test',
    'dict2namespace'
]


import torchvision.transforms as transforms
from PIL import Image
import torch
import os

def imgdir_to_tensor(content_dir,content_shape,order="CHW",max_num=30,extensions=['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']):
    """
    Reads one or more images from a directory or file and converts them to a tensor.

    This function can handle both a single image file and a directory of images.
    It resizes the images to a specified shape and converts them to a PyTorch
    tensor with values in the range `[0, 1]`.

    Args:
        content_dir (str): The path to the image file or directory.
        content_shape (list of int): The target shape `[H, W]` to resize the
            images to. If `H` is less than or equal to 0, no resizing is performed.
        order (str, optional): The desired dimension order of the output tensor.
            Can be "CHW" (channels, height, width) or "HWC" (height, width,
            channels). Defaults to "CHW".
        max_num (int, optional): The maximum number of images to read from a
            directory. Defaults to 30.
        extensions (list of str, optional): A list of file extensions to consider
            when reading from a directory. Defaults to `['.png', '.jpg', '.jpeg',
            '.PNG', '.JPG', '.JPEG']`.

    Returns:
        torch.Tensor: A tensor containing the image data. Its shape will be
        `(N, C, H, W)` if `order` is "CHW", or `(N, H, W, C)` if `order` is "HWC",
        where `N` is the number of images.

    Raises:
        ValueError: If `content_dir` is not a valid file or directory.
    """

    ts=None
    if content_shape[0] <=0:
        ts= transforms.Compose([
        # transforms.Resize(content_shape),
        transforms.ToTensor() #[0,255] ->>[0,1]
        ])
    else:
        ts= transforms.Compose([
        transforms.Resize(content_shape),
        transforms.ToTensor() #[0,255] ->>[0,1]
        ])

    im_list = []

    if os.path.isfile(content_dir):
        # single file
        content_image = Image.open(content_dir)
        im_list.append(ts(content_image)) # after transform is [C,H,W]
    elif os.path.isdir(content_dir):
        # dir files
        for file_name in os.listdir(content_dir):
            if any(file_name.endswith(extension) for extension in ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']):
                content_image = Image.open(os.path.join(content_dir,file_name))
                im_list.append(ts(content_image)) # after transform is [C,H,W] 
    else:
        raise ValueError("Dot a dir or file")

    if (len(im_list) > max_num ):
        im_list = im_list[0:max_num]

    img_tensor = torch.stack(im_list,dim=0) # [N,C,H,W]

    if order =='HWC':
        img_tensor = img_tensor.permute(0,2,3,1)

    return img_tensor

def dict2namespace(config):
    """
    Recursively converts a dictionary to a namespace object.

    This function is useful for converting configuration dictionaries (e.g.,
    from a YAML file) into `argparse.Namespace` objects, which allow for
    attribute-style access to the configuration values.

    Args:
        config (dict): The dictionary to be converted.

    Returns:
        argparse.Namespace: A namespace object with the same keys and values
        as the input dictionary.
    """
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace

# A recursive function to convert a Namespace object to a dictionary
def namespace2dict(namespace_obj):
    """
    Recursively converts a namespace object to a dictionary.

    This is the inverse of `dict2namespace`, allowing for easy serialization
    of configuration objects to formats like JSON or YAML.

    Args:
        namespace_obj (argparse.Namespace): The namespace object to be
            converted.

    Returns:
        dict: A dictionary representation of the namespace object.
    """
    if isinstance(namespace_obj, argparse.Namespace):
        return {key: namespace2dict(value) for key, value in vars(namespace_obj).items()}
    else:
        return namespace_obj


