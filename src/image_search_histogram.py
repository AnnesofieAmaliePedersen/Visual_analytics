# imports
import cv2

# extract colour histograms
def extract_colour_histogram(image):
    hist = cv2.calcHist([image],
                    [0,1,2],
                    None,
                    [256,256,256],
                    [0,256, 0,256, 0,256])
    hist = cv2.normalize(hist, hist, 0, 1.0, cv2.NORM_MINMAX)
    return hist

# compare histograms
def compare_histograms(hist1, hist2):
    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CHISQR)