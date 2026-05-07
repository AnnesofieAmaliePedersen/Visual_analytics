# imports
import os
import numpy as np
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.applications.vgg16 import VGG16
from image_search_vgg16 import extract_features
from load_data import load_data
import argparse

# filepath
DATA_PATH = os.path.join("in", "flowers")

def main():
    # output path
    output_dir = "out"
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "top_5_vgg16.csv")

    # argparse
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=str,
        default="image_0246.jpg",
        help="Target image filename")

    args = parser.parse_args()

    TARGET_IMAGE = args.target

    # load filenames and filepaths
    _, filenames, filepaths = load_data(DATA_PATH, load_images=False) 

    # load model
    model = VGG16(weights='imagenet', 
              include_top=False,
              pooling='avg',
              input_shape=(224, 224, 3))
    
    # extract features
    feature_list = []
    for path in filepaths:
        features = extract_features(path, model)
        feature_list.append(features)

    feature_list = np.array(feature_list)

    # target image
    target_index = filenames.index(TARGET_IMAGE)

    # nearest neighbours
    neighbors = NearestNeighbors(n_neighbors=6,
                                algorithm='brute',
                                metric='cosine').fit(feature_list)
    distances, indices = neighbors.kneighbors([feature_list[target_index]])

    # results
    results = [("target", 0.0)]
    for i in range(1,6):
        idx = indices[0][i]
        dist = distances[0][i]
        filename = filenames[idx]
        results.append((filename, round(float(dist), 2)))
    
    # save csv
    with open(csv_path, "w") as f:
        f.write("filename, distance\n")
        for filename, distance in results:
            f.write(f"{filename},{distance}\n")
    
if __name__ == "__main__":
    main()

