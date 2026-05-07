# imports
import os
import cv2

# load data. datadir: path to folder. load_images: whether to load images (cv2)
def load_data(data_dir, load_images=True):
    images = []
    filenames = []
    filepaths = []

    for filename in sorted(os.listdir(data_dir)):
        filepath = os.path.join(data_dir, filename)

        filenames.append(filename)
        filepaths.append(filepath)

        if load_images:
            image = cv2.imread(filepath)
            if image is not None:
                images.append(image)
            else: 
                images.append(None)

    if load_images:
        return images, filenames, filepaths
    else:
        return None, filenames, filepaths
