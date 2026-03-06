import cv2
import numpy as np
from keras.applications.resnet50 import ResNet50
from keras.layers import Conv2D, Flatten, GlobalAveragePooling2D
from keras.models import Model
from termcolor import cprint

base_model = ResNet50(weights="imagenet", include_top=False)
# model = Model(model.input, model.get_layer("conv5_block3_2_bn").output)
x = base_model.get_layer("conv5_block3_2_bn").output
x = GlobalAveragePooling2D()(x)

model = Model(inputs=base_model.input, outputs=x)


def Resnet_18(img):
    cprint("==========================================", color="yellow")
    cprint("[🔗]Extracting Resnet 18 Features.", color="magenta", on_color="on_grey", attrs=["bold"])
    cprint("=============================================", color="yellow")
    img = cv2.resize(img, dsize=(224, 224))

    img = np.expand_dims(img, axis=0)

    output = model.predict(img)

    output = np.squeeze(output)

    output = cv2.resize(output, dsize=(28, 28))

    return output

# img1 = cv2.imread(
#     "../Dataset/Malware_Images/AgentTesla/0a0a341eb3849788273e62d2acd28de82942f01396c7543f85a5b8a8420e0c44.png")
#
# Resnet_18(img1)
