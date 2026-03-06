import os
import cv2
import numpy as np
import pandas as pd
from Feature_Extraction_old.Resnet_18 import Resnet_18
from Feature_Extraction_old.Textural_pattern import Textural_pattern
from termcolor import cprint


def Read_data(DB, model):
    if DB == "Malware_Images" and model == "Model1":
        path = "Dataset/Malware_Images"
        Feat = []
        Label = []
        classes = os.listdir(path)
        complete_class_path = [os.path.join(path, j) for j in classes]
        for index, c in enumerate(complete_class_path):
            cprint(f"[🔍]Currently Extracting class {classes[index]}", color="cyan", attrs=["bold"])
            images = os.listdir(c)

            for image_count, img in enumerate(images):
                cprint(f"[⚠️]Extracting {classes[index]}:Image{image_count}/{len(images)}",color="white",on_color="on_yellow")
                img_path = os.path.join(c, img)
                img1 = cv2.imread(img_path)
                img1 = img1 / 255.0
                Resnet_18_Feat = Resnet_18(img1)

                Feat.append(Resnet_18_Feat)
                Label.append(index)
        os.makedirs(f"data_loader/{DB}/{model}/", exist_ok=True)
        np.save(f"data_loader/{DB}/{model}/Features.npy", np.array(Feat))
        np.save(f"data_loader/{DB}/{model}/Labels.npy", np.array(Label))

    if DB == "Malimg" and model == "Model1":
        path = "Dataset/Malimg/malimg_paper_dataset_imgs"
        Feat = []
        Label = []
        classes = os.listdir(path)

        complete_class_path = [os.path.join(path, j) for j in classes]

        for index, c in enumerate(complete_class_path):
            cprint(f"[🔍]Currently Extracting class {classes[index]}", color="cyan", attrs=["bold"])
            images = os.listdir(c)

            for image_count, img in enumerate(images):
                cprint(f"[⚠️]Extracting {classes[index]}:Image{image_count}/{len(images)}",color="white",on_color="on_yellow")
                img_path = os.path.join(c, img)
                img1 = cv2.imread(img_path)
                img1 = img1 / 255.0
                Resnet_18_Feat = Resnet_18(img1)

                Feat.append(Resnet_18_Feat)
                Label.append(index)
        os.makedirs(f"data_loader/{DB}/{model}/", exist_ok=True)
        np.save(f"data_loder/{DB}/{model}/Features.npy", np.array(Feat))
        np.save(f"data_loader/{DB}/{model}/Labels.npy", np.array(Label))

    if DB == "Malware_Images" and model == "Model2":
        path = "Dataset/Malware_Images"
        Feat = []
        Label = []
        classes = os.listdir(path)
        complete_class_path = [os.path.join(path, j) for j in classes]
        for index, c in enumerate(complete_class_path):
            cprint(f"[🔍]Currently Extracting class {classes[index]}", color="cyan", attrs=["bold"])
            images = os.listdir(c)

            for image_count, img in enumerate(images):
                cprint(f"[⚠️]Extracting {classes[index]}:Image{image_count}/{len(images)}",color="white",on_color="on_yellow")
                img_path = os.path.join(c, img)
                img1 = cv2.imread(img_path)
                img1 = img1 / 255.0
                # Resnet_18_Feat = Resnet_18(img1)

                Feat.append(img1)
                Label.append(index)
        os.makedirs(f"data_loader/{DB}/{model}/", exist_ok=True)
        np.save(f"data_loader/{DB}/{model}/Features.npy", np.array(Feat))
        np.save(f"data_loader/{DB}/{model}/Labels.npy", np.array(Label))

    if DB == "Malimg" and model == "Model2":
        path = "Dataset/Malimg/malimg_paper_dataset_imgs"
        Feat = []
        Label = []
        classes = os.listdir(path)

        complete_class_path = [os.path.join(path, j) for j in classes]

        for index, c in enumerate(complete_class_path):
            cprint(f"[🔍]Currently Extracting class {classes[index]}", color="cyan", attrs=["bold"])
            images = os.listdir(c)

            for image_count, img in enumerate(images):
                cprint(f"[⚠️]Extracting {classes[index]}:Image{image_count}/{len(images)}",color="white",on_color="on_yellow")
                img_path = os.path.join(c, img)
                img1 = cv2.imread(img_path)
                img1 = img1 / 255.0
                # Resnet_18_Feat = Resnet_18(img1)

                Feat.append(img1)
                Label.append(index)
        os.makedirs(f"data_loader/{DB}/{model}/", exist_ok=True)
        np.save(f"data_loader/{DB}/{model}/Features.npy", np.array(Feat))
        np.save(f"data_loader/{DB}/{model}/Labels.npy", np.array(Label))



    if DB == "Malware_Images" and model == "Model2":
        path = "Dataset/Malware_Images"
        Feat = []
        Label = []
        classes = os.listdir(path)
        complete_class_path = [os.path.join(path, j) for j in classes]
        for index, c in enumerate(complete_class_path):
            cprint(f"[🔍]Currently Extracting class {classes[index]}", color="cyan", attrs=["bold"])
            images = os.listdir(c)

            for image_count, img in enumerate(images):
                cprint(f"[⚠️]Extracting {classes[index]}:Image{image_count}/{len(images)}",color="white",on_color="on_yellow")
                img_path = os.path.join(c, img)
                img1 = cv2.imread(img_path)
                img1 = img1 / 255.0
                # Resnet_18_Feat = Resnet_18(img1)
                Text_pat = Textural_pattern(img1)
                Feat.append(Text_pat)
                Label.append(index)
        os.makedirs(f"data_loader/{DB}/{model}/", exist_ok=True)
        np.save(f"data_loader/{DB}/{model}/Features.npy", np.array(Feat))
        np.save(f"data_loader/{DB}/{model}/Labels.npy", np.array(Label))

    if DB == "Malimg" and model == "Model2":
        path = "Dataset/Malimg/malimg_paper_dataset_imgs"
        Feat = []
        Label = []
        classes = os.listdir(path)

        complete_class_path = [os.path.join(path, j) for j in classes]

        for index, c in enumerate(complete_class_path):
            cprint(f"[🔍]Currently Extracting class {classes[index]}", color="cyan", attrs=["bold"])
            images = os.listdir(c)

            for image_count, img in enumerate(images):
                cprint(f"[⚠️]Extracting {classes[index]}:Image{image_count}/{len(images)}",color="white",on_color="on_yellow")
                img_path = os.path.join(c, img)
                img1 = cv2.imread(img_path)
                img1 = img1 / 255.0
                # Resnet_18_Feat = Resnet_18(img1)
                Textural_pattern1 = Textural_pattern(img1)
                Feat.append(Textural_pattern1)
                Label.append(index)
        os.makedirs(f"data_loader/{DB}/{model}/", exist_ok=True)
        np.save(f"data_loader/{DB}/{model}/Features.npy", np.array(Feat))
        np.save(f"data_loader/{DB}/{model}/Labels.npy", np.array(Label))