# Image search using colour histograms and CNN embeddings
This project implements two different approaches for retrieving the five most similar images to a given target image. The objective is to compare a simple colour-based approach with a deep learning-based approach to evaluate their effectiveness in determining image similarity. The first approach determines similarity based on colour histogram comparison implemented with OpenCV, while the second uses a feature-based method in which image embeddings are extracted using a pretrained VGG16 convolutional neural network and compared to identify similar images.

## Data
The dataset is a collection of over 1000 images of flowers from 17 different categories, provided by the Visual Geometry Group at the University of Oxford, and is commonly used for image classification. The dataset can be downloaded from the following link: https://www.robots.ox.ac.uk/~vgg/data/flowers/17/. The images should be placed in the following directory: `in/flowers`

## Repo structure
```
Assignment1/
|
├── in/                             
|   └── flowers/                    # input data
|
├── out/
|   ├── top_5_histogram.csv         # results from colour histogram 
|   └── top_5_vgg16.csv             # results from CNN embeddings
|
├── src/
|   ├── image_search_histogram.py   # histogram based image search implementation
|   ├── image_search_vgg16.py       # VGG16 based image search implementation
|   ├── load_data.py                # data loading utilities
|   ├── main_histogram.py           # pipeline: histogram based image search
|   └── main_vgg16.py               # pipeline: VGG16 based image search
|
├── README.md
├── requirements.txt                # python dependencies
└── setup.sh                        # environment setup
```
## Rerunning the analysis
### 1. Set up the virtual environment and install dependencies
Run the included setup.sh script:
```
bash setup.sh
```
This will create a virtual environment and install the required packages through following steps:
```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
deactivate
```
### 2. Activate the environment
After setup, the environment must be activated before running the scripts to ensure the correct Python packages are used:
```
source venv/bin/activate
```

### 3. Run the scripts
#### Colour histogram
```
python src/main_histogram.py
```
This script extracts colour histograms for all images using `cv2.calcHist` across all three colour channels, normalizes the histograms, and compares them using the Chi-Square distance (`cv2.HISTCMP_CHISQR`). The five images with the lowest distance, i.e. the most similar images, are saved to `out/top_5_histogram.csv`.
Optional arguments:
```
--target
```

#### VGG16
```
Python src/main_vgg16.py
```
This script extracts feature embeddings for all images using a pretrained VGG16 model with the classification layer removed and compares them using cosine distance with `NearestNeighbours`. The five images with the lowest distance, i.e. the most similar images, are saved to `out/top_5_vgg16.csv`. 
Optional arguments:
```
--target
```

#### Optional command line arguments
The scripts accepts a `--target` argument to specify a target image. If the argument is not specified, the script uses `image_0246.jpg` as default target image. 

### 4. Deactivate environment
When finished rerunning the analysis, deactivate the environment:
```
deactivate
```

## Summary of results
### Colour histogram
The results are available as csv files in `out/top_5_histogram.csv` and `out/top_5_vgg16.csv`.

```
filename, distance
target,0.0
image_0315.jpg,110.97
image_0740.jpg,111.78
image_0797.jpg,112.35
image_0510.jpg,112.45
image_0551.jpg,112.7
```
The output shows the five images most similar to the target image based on histogram comparison, along with their corresponding distance values. The distance values are relatively high because the histogram-based approach relies solely on colour distribution rather than content or structure, which can lead to visually different images being identified as similar.
### VGG16
```
filename, distance
target,0.0
image_0245.jpg,0.15
image_0244.jpg,0.2
image_0277.jpg,0.2
image_0243.jpg,0.2
image_0241.jpg,0.21
```
The output shows the five images most similar to the target image based on VGG16 feature embeddings, along with their corresponding cosine distance values. The distance values are significantly lower as the VGG16-based approach captures higher-level visual features resulting in more meaningful similarity. 

## Limitations and possible improvements
Both approaches successfully retrieve similar images, but they also have certain limitations. The histogram-based approach is limited to comparing colour distributions and does not capture higher-level features such as shape, objects or texture. This makes the approach less suitable for tasks where image content is important. The VGG16-based approach captures these higher-level features, but its performance is limited by the fact that it relies on a pretrained model that was not specifically trained on this dataset. Fine-tuning the VGG16 model on the flower dataset could therefore lead to more meaningful representations. Furthermore, since the weaknesses of one approach correspond to the strengths of the other, a combination of the two approaches could result in more robust results.


