from Descriptor_patterns.Local_Binary_Pattern import local_binary_pattern
from Descriptor_patterns.Local_ternary_pattern import calculate_ltp
import cv2

def Textural_pattern(img):

    if len(img.shape)==2:
        img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    out1 = local_binary_pattern(img)
    out2 = calculate_ltp(out1)

    return out2