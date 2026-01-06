import pytest
import numpy as np
from indexer.feature_extractor import FeatureExtractor
from utils.color_utils import ColorExtractor

def test_color_extraction():
    extractor = ColorExtractor()
    # Create a red square
    red_img = np.zeros((100, 100, 3), dtype=np.uint8)
    red_img[:, :, 2] = 255 # BGR -> R is canal 2
    
    color = extractor.get_dominant_color(red_img)
    # Note: Depending on HSV ranges, might need careful check
    assert color == "red"

def test_color_similarity():
    extractor = ColorExtractor()
    assert extractor.get_color_similarity("red", "red") == 1.0
    assert extractor.get_color_similarity("red", "blue") == 0.0

@pytest.mark.skip(reason="Requires models to be downloaded")
def test_feature_extractor_init():
    extractor = FeatureExtractor()
    assert extractor is not None
