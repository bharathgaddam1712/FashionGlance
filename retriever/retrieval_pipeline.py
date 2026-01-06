from typing import List, Dict, Any, Optional
import time
import logging
import numpy as np
import yaml
from retriever.query_parser import QueryParser
from retriever.search_engine import SearchEngine

logger = logging.getLogger(__name__)

class RetrievalPipeline:
    """Implements 2-stage compositional retrieval with weighted re-ranking."""

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.parser = QueryParser()
        self.search_engine = SearchEngine(config_path)
        self.weights = self.config['retrieval']['compositional_weights']
        self.thresholds = self.config['retrieval']['thresholds']

    def search(self, query_text: str) -> Dict[str, Any]:
        """Executes 2-stage search: Global Retrieval -> Contextual Re-ranking."""
        start_time = time.time()
        latencies = {}

        # 1. Query Parsing
        p_start = time.time()
        parsed_query = self.parser.parse(query_text)
        latencies["parsing"] = (time.time() - p_start) * 1000

        # Stage 1: Vector Search (Global)
        s1_start = time.time()
        q_global = self.search_engine.embed_text(query_text)
        candidates = self.search_engine.search_stage_1(q_global, limit=50)
        latencies["stage_1_retrieval"] = (time.time() - s1_start) * 1000

        # Stage 2: Compositional Re-ranking
        s2_start = time.time()
        
        # Embed context prompts zero-shot
        q_scene = self.search_engine.embed_text(parsed_query['scene_prompt']) if parsed_query['scene_prompt'] else None
        q_action = self.search_engine.embed_text(parsed_query['action_prompt']) if parsed_query['action_prompt'] else None
        
        re_ranked = self._rerank(candidates, q_global, q_scene, q_action, parsed_query)
        latencies["stage_2_reranking"] = (time.time() - s2_start) * 1000

        # Post-Processing & Filtering
        final_results = re_ranked[:self.config['retrieval']['top_k']]
        total_latency = (time.time() - start_time) * 1000
        
        return {
            "query": query_text,
            "parsed": parsed_query,
            "results": final_results,
            "latency_ms": total_latency,
            "breakdown": latencies
        }

    def _cosine_sim(self, v1: List[float], v2: List[float]) -> float:
        """Helper to calculate cosine similarity between two vectors."""
        if not v1 or not v2: return 0.0
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))

    def _rerank(self, 
                candidates: List[Dict[str, Any]], 
                q_global: np.ndarray,
                q_scene: Optional[np.ndarray],
                q_action: Optional[np.ndarray],
                parsed_query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Applies compositional weighting and thresholds."""
        reranked = []
        
        # Dynamic Weighting Logic:
        # If specific anatomical items or colors are mentioned, heavily favor the 'action' channel.
        current_weights = self.weights.copy()
        if parsed_query['clothing_items'] or parsed_query['is_anatomical']:
            current_weights = {
                'global_sim': 0.2, # Further reduce global focus
                'scene_sim': 0.1,  # Maintain context lightly
                'action_sim': 0.7  # Strongest focus on the specific torso/legs view
            }
        
        for res in candidates:
            vectors = res['vectors']
            
            # 1. Global CLIP Similarity
            global_sim = res['score']
            
            # 2. Scene Similarity
            r_scene = vectors.get('scene')
            scene_sim = self._cosine_sim(q_scene.tolist(), r_scene) if q_scene is not None else global_sim
            
            # 3. Action Similarity
            r_action = vectors.get('action')
            action_sim = self._cosine_sim(q_action.tolist(), r_action) if q_action is not None else global_sim

            # Filter by Scene Threshold (Requirement 5)
            if q_scene is not None and scene_sim < self.thresholds['scene_min_sim']:
                continue

            # Weighted Scoring with dynamic weights
            final_score = (
                current_weights['global_sim'] * global_sim +
                current_weights['scene_sim'] * scene_sim +
                current_weights['action_sim'] * action_sim
            )
            
            res['score'] = final_score
            res['similarities'] = {
                "global": global_sim,
                "scene": scene_sim,
                "action": action_sim
            }
            # Clean up vectors to keep response small
            if 'vectors' in res: del res['vectors']
            reranked.append(res)
            
        return sorted(reranked, key=lambda x: x['score'], reverse=True)
