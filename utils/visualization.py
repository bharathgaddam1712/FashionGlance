import matplotlib.pyplot as plt
import cv2
from pathlib import Path
from typing import List, Dict, Any

class Visualizer:
    """Helper for displaying and saving retrieval results."""

    def __init__(self, dataset_path: str = "./Dataset/"):
        self.dataset_path = Path(dataset_path)

    def display_results(self, query: str, results: List[Dict[str, Any]], save_path: str = None):
        """Displays a grid of top search results."""
        if not results:
            print(f"No results for query: {query}")
            return

        fig, axes = plt.subplots(1, len(results), figsize=(15, 5))
        if len(results) == 1:
            axes = [axes]

        fig.suptitle(f"Query: {query}", fontsize=16)

        for ax, res in zip(axes, results):
            img_path = self.dataset_path / res['payload']['path']
            img = cv2.imread(str(img_path))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                ax.set_title(f"Score: {res['score']:.2f}")
                ax.axis('off')
                
                # Add color info
                upper = res['payload'].get('upper_color', 'N/A')
                lower = res['payload'].get('lower_color', 'N/A')
                ax.text(0.5, -0.1, f"U: {upper}, L: {lower}", 
                        ha='center', transform=ax.transAxes, fontsize=10)
            else:
                ax.text(0.5, 0.5, "Image Not Found", ha='center')
                ax.axis('off')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            print(f"Results saved to {save_path}")
        else:
            plt.show()
