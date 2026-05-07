# imports
import os
from image_search_histogram import extract_colour_histogram, compare_histograms
from load_data import load_data
import argparse

# filepath
DATA_PATH = os.path.join("in", "flowers")


# main
def main():
    # output path
    output_dir = "out"
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "top_5_histogram.csv")

    # argparse
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=str,
        default="image_0246.jpg",
        help="Target image filename")
    
    args = parser.parse_args()

    TARGET_IMAGE = args.target

    # load images and filenames
    images, filenames, _ = load_data(DATA_PATH, load_images=True)

    # target image
    target_index = filenames.index(TARGET_IMAGE)
    target_image = images[target_index]
    target_hist = extract_colour_histogram(target_image)
    results = []

    # all images
    for image, filename in zip(images, filenames):
        hist = extract_colour_histogram(image)
        distance = compare_histograms(target_hist, hist)

        if filename == TARGET_IMAGE:
            results.append(("target", 0.0))
        else:
            results.append((filename, round(distance, 2)))
    
    # sort low to high
    results = sorted(results, key=lambda x: x[1])
    top_5 = results[:6]

    # save csv
    with open(csv_path, "w") as f:
        f.write("filename, distance\n")
        for filename, distance in top_5:
            f.write(f"{filename},{distance}\n")

if __name__ == "__main__":
    main()