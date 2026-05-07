# imports
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input

# extract features
def extract_features(img_path, model):

    # define shape
    input_shape = (224, 224, 3)

    # load image
    img = load_img(img_path, target_size=(input_shape[0], 
                                          input_shape[1]))

    # convert to array
    img_array = img_to_array(img)
    
    # expand
    img_array_expanded = np.expand_dims(img_array, axis=0)

    # preprocess
    img_preprocessed = preprocess_input(img_array_expanded)

    # create feature representation
    features = model.predict(img_preprocessed, verbose=False)

    # flatten
    features_flattened = features.flatten()
    
    return features_flattened