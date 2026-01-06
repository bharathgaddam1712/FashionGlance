import onnxruntime as ort
import numpy as np
from PIL import Image
import cv2
from transformers import CLIPProcessor
from ultralytics import YOLO
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional

class FeatureExtractor:
    """Extracts compositional features: Global, Scene (Masked), and Action (Person)."""

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # 1. YOLO for Person Detection
        self.yolo = YOLO(self.config['models']['yolo_v8'])
        
        # 2. CLIP ONNX (Projected 512-d)
        vision_onnx_path = Path("./models/clip_vision.onnx")
        self.ort_session = ort.InferenceSession(
            str(vision_onnx_path), 
            providers=['CPUExecutionProvider']
        )
        self.processor = CLIPProcessor.from_pretrained(
            self.config['models']['clip_model_name']
        )

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Standard CLIP preprocessing for ONNX."""
        img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=img, return_tensors="np")
        return inputs['pixel_values'].astype(np.float32)

    def _get_clip_embedding(self, image_np: np.ndarray) -> np.ndarray:
        """Runs image through CLIP ONNX and returns normalized 512-d vector."""
        processed_img = self.preprocess_image(image_np)
        outputs = self.ort_session.run(None, {'pixel_values': processed_img})
        embedding = outputs[0][0] # projected image_features
        return embedding / np.linalg.norm(embedding)

    def extract_features(self, image_path: str) -> Dict[str, Any]:
        """Orchestrates 3-way feature extraction."""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        # --- A. Global Embedding ---
        global_vec = self._get_clip_embedding(image)

        # --- B. Person Detection ---
        results = self.yolo(image, verbose=False)[0]
        persons = [box for box in results.boxes if int(box.cls[0]) == 0] # Class 0 is person

        # --- C. Action Vector (Person Crop) ---
        action_vec = global_vec # Fallback
        largest_person = None
        if persons:
            # Pick largest person by area
            largest_person = max(persons, key=lambda b: (b.xyxy[0][2]-b.xyxy[0][0]) * (b.xyxy[0][3]-b.xyxy[0][1]))
            x1, y1, x2, y2 = map(int, largest_person.xyxy[0])
            # Add small padding
            h, w = image.shape[:2]
            p = 10
            crop = image[max(0, y1-p):min(h, y2+p), max(0, x1-p):min(w, x2+p)]
            if crop.size > 0:
                action_vec = self._get_clip_embedding(crop)

        # --- D. Scene Vector (Masked Image) ---
        scene_image = image.copy()
        for p_box in persons:
            x1, y1, x2, y2 = map(int, p_box.xyxy[0])
            # Black out person to focus CLIP on background scene
            cv2.rectangle(scene_image, (x1, y1), (x2, y2), (0, 0, 0), -1)
        
        scene_vec = self._get_clip_embedding(scene_image)

        return {
            "global_vector": global_vec.tolist(),
            "scene_vector": scene_vec.tolist(),
            "action_vector": action_vec.tolist(),
            "has_person": len(persons) > 0,
            "person_count": len(persons)
        }
