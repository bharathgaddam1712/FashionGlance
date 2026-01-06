import os
from typing import List, Dict, Any
import yaml
import logging
import json
import traceback
from pathlib import Path
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from indexer.feature_extractor import FeatureExtractor
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class IndexingPipeline:
    """Orchestrates image processing and multi-vector indexing into Qdrant."""

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.db_path = self.config['qdrant'].get('path', "./qdrant_db") 
        self.client = None
        self._init_client()
        
        self.extractor = FeatureExtractor(config_path)+
        self.collection_name = self.config['qdrant']['collection_name']
        
        self._setup_collection()

    def _init_client(self):
        """Initializes Qdrant client."""
        if 'path' in self.config['qdrant']:
            self.client = QdrantClient(path=self.config['qdrant']['path'])
        else:
            self.client = QdrantClient(url=self.config['qdrant']['url'])

    def _setup_collection(self):
        """Creates/resets Qdrant collection with compositional named vectors."""
        try:
            # We recreate the collection to ensure schema matches the new 3-way vectors
            logger.info(f"Recreating collection: {self.collection_name}")
            self.client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "global": VectorParams(size=512, distance=Distance.COSINE),
                    "scene": VectorParams(size=512, distance=Distance.COSINE),
                    "action": VectorParams(size=512, distance=Distance.COSINE)
                }
            )
        except Exception as e:
            logger.error(f"Error setting up collection: {e}")
            raise

    def run(self):
        """Executes the indexing pipeline."""
        dataset_path = Path(self.config['dataset_path'])
        image_files = list(dataset_path.glob("*.jpg")) + list(dataset_path.glob("*.png"))
        
        logger.info(f"Found {len(image_files)} images in {dataset_path}")
        
        points = []
        batch_size = self.config['thresholds']['max_batch_size']
        
        for i, img_path in enumerate(tqdm(image_files, desc="Indexing Images")):
            rel_path = str(img_path.relative_to(dataset_path))
            
            try:
                data = self.extractor.extract_features(str(img_path))
                
                points.append(PointStruct(
                    id=i,
                    vector={
                        "global": data['global_vector'],
                        "scene": data['scene_vector'],
                        "action": data['action_vector']
                    },
                    payload={
                        "path": rel_path,
                        "has_person": data['has_person'],
                        "person_count": data['person_count']
                    }
                ))

                if len(points) >= batch_size:
                    self.client.upsert(collection_name=self.collection_name, points=points)
                    points = []
            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")
                continue

        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)

        logger.info("Indexing completed successfully.")

    def close(self):
        """Closes the Qdrant client."""
        if self.client:
            del self.client
            self.client = None

if __name__ == "__main__":
    pipeline = None
    try:
        pipeline = IndexingPipeline()
        pipeline.run()
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        traceback.print_exc()
    finally:
        if pipeline:
            pipeline.close()
