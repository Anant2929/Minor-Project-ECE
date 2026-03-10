import numpy as np
import math
import os

def calculate_psnr(original, compressed):
    """
    Peak Signal-to-Noise Ratio (PSNR) calculate karta hai.
    Higher is better. Typically 30dB+ is good.
    """
    mse = np.mean((original - compressed) ** 2)
    if mse == 0:
        return 100  # No noise, perfect match
    max_pixel = 255.0
    psnr = 20 * math.log10(max_pixel / math.sqrt(mse))
    return round(psnr, 2)

def calculate_mse(original, compressed):
    """
    Mean Squared Error. Lower is better.
    """
    mse = np.mean((original - compressed) ** 2)
    return round(mse, 2)

def get_size_format(b, factor=1024, suffix="B"):
    """
    Bytes ko KB/MB mein convert karta hai display ke liye.
    """
    for unit in ["", "K", "M", "G", "T", "P", "E", "Z"]:
        if b < factor:
            return f"{b:.2f}{unit}{suffix}"
        b /= factor
    return f"{b:.2f}Y{suffix}"