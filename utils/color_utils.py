import cv2
import numpy as np
from typing import Tuple, List

class ColorExtractor:
    """Utility for extracting dominant colors and mapping them to semantic names."""

    # HSV Ranges for common colors
    # (H_min, S_min, V_min), (H_max, S_max, V_max), Color Name
    COLOR_RANGES = [
        ((0, 50, 50), (10, 255, 255), "red"),
        ((170, 50, 50), (180, 255, 255), "red"),
        ((11, 50, 50), (25, 255, 255), "orange"),
        ((26, 50, 50), (35, 255, 255), "yellow"),
        ((36, 50, 50), (85, 255, 255), "green"),
        ((86, 50, 50), (125, 255, 255), "blue"),
        ((126, 50, 50), (145, 255, 255), "purple"),
        ((146, 50, 50), (169, 255, 255), "pink"),
        ((0, 0, 0), (180, 255, 30), "black"),
        ((0, 0, 200), (180, 40, 255), "white"),
        ((0, 0, 40), (180, 40, 199), "grey"),
        ((10, 50, 20), (20, 255, 100), "brown")
    ]

    @staticmethod
    def get_dominant_color(image: np.ndarray) -> str:
        """
        Extracts the dominant semantic color from an image crop using HSV histogram.
        
        Args:
            image: BGR image crop (numpy array).
            
        Returns:
            Semantic color name (e.g., "red", "blue").
        """
        if image is None or image.size == 0:
            return "unknown"

        # Convert to HSV
        hsv_img = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        best_color = "unknown"
        max_pixels = -1

        for lower, upper, color_name in ColorExtractor.COLOR_RANGES:
            mask = cv2.inRange(hsv_img, np.array(lower), np.array(upper))
            pixels = cv2.countNonZero(mask)
            
            if pixels > max_pixels:
                max_pixels = pixels
                best_color = color_name

        return best_color

    @staticmethod
    def get_color_similarity(color1: str, color2: str) -> float:
        """
        Simple similarity score between two color names.
        
        Args:
            color1: First color name.
            color2: Second color name.
            
        Returns:
            Similarity score between 0.0 and 1.0.
        """
        if color1 == color2:
            return 1.0
        # Optional: Add logic for related colors (e.g., red and orange)
        return 0.0
