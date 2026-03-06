import cv2
import numpy as np
from matplotlib import pyplot as plt


def get_pixel(img, center, x, y):
    new_value = 0

    try:
        # If local neighbourhood pixel
        # value is greater than or equal
        # to center pixel values then
        # set it to 1
        if img[x][y] >= center:
            new_value = 1

    except:
        # Exception is required when
        # neighbourhood value of a center
        # pixel value is null i.e. values
        # present at boundaries.
        pass

    return new_value


# Function for calculating LBP
def lbp_calculated_pixel(img, x, y):
    center = img[x][y]

    val_ar = []

    # top_left
    val_ar.append(get_pixel(img, center, x - 1, y - 1))

    # top
    val_ar.append(get_pixel(img, center, x - 1, y))

    # top_right
    val_ar.append(get_pixel(img, center, x - 1, y + 1))

    # right
    val_ar.append(get_pixel(img, center, x, y + 1))

    # bottom_right
    val_ar.append(get_pixel(img, center, x + 1, y + 1))

    # bottom
    val_ar.append(get_pixel(img, center, x + 1, y))

    # bottom_left
    val_ar.append(get_pixel(img, center, x + 1, y - 1))

    # left
    val_ar.append(get_pixel(img, center, x, y - 1))

    # Now, we need to convert binary
    # values to decimal
    power_val = [1, 2, 4, 8, 16, 32, 64, 128]

    val = 0

    for i in range(len(val_ar)):
        val += val_ar[i] * power_val[i]

    return val


def local_binary_pattern(img_bgr):
    # Convert input to grayscale first
    if len(img_bgr.shape) == 3:
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        height, width = img_gray.shape

        img_lbp = np.zeros((height, width), np.uint8)

        for i in range(height):
            for j in range(width):
                img_lbp[i, j] = lbp_calculated_pixel(img_gray, i, j)

        return img_lbp
    else:
        # img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        height, width = img_bgr.shape

        img_lbp = np.zeros((height, width), np.uint8)

        for i in range(height):
            for j in range(width):
                img_lbp[i, j] = lbp_calculated_pixel(img_bgr, i, j)

        return img_lbp

