import onnxruntime as ort
from transformers import CLIPProcessor
from qdrant_client import QdrantClient
from qdrant_client.models import QueryResponse, PointStruct
import yaml
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

class SearchEngine:
    """Handles vector search and retrieval against Qdrant multi-vector collection."""

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.client = QdrantClient(path=self.config["qdrant"]["path"])
        self.collection_name = self.config["qdrant"]["collection_name"]

        # CLIP Text Encoder (ONNX)
        text_onnx_path = Path("./models/clip_text.onnx")
        self.ort_session = ort.InferenceSession(
            str(text_onnx_path),
            providers=["CPUExecutionProvider"]
        )
        self.processor = CLIPProcessor.from_pretrained(
            self.config["models"]["clip_model_name"]
        )

    def embed_text(self, text: str) -> np.ndarray:
        """Generate CLIP text embedding."""
        if not text:
            return np.zeros(512)
            
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        outputs = self.ort_session.run(
            None,
            {
                "input_ids": inputs["input_ids"].numpy().astype(np.int64),
                "attention_mask": inputs["attention_mask"].numpy().astype(np.int64),
            },
        )
        embedding = outputs[0][0]
        return embedding / np.linalg.norm(embedding)

    def search_stage_1(self, query_vec: np.ndarray, limit: int = 50) -> List[Dict[str, Any]]:
        """Stage 1: Retrieve top-K candidates using global vector."""
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec.tolist(),
            using="global",
            limit=limit,
            with_payload=True,
            with_vectors=True # We need vectors for stage 2 re-ranking
        )

        return [
            {
                "id": p.id,
                "score": p.score,
                "payload": p.payload,
                "vectors": p.vector
            }
            for p in response.points
        ]
