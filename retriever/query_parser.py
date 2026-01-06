import re
from typing import Dict, Any, List

class QueryParser:
    """Extracts structured information (colors, items, environment, action) from queries."""

    def __init__(self):
        # 1. Broad Color Palette
        self.colors = [
            "red", "blue", "green", "yellow", "orange", "pink", "purple", "black", "white", "grey", "brown",
            "navy", "maroon", "beige", "olive", "teal", "ivory", "charcoal", "emerald", "lavender", "burgundy", 
            "tan", "khaki", "cream", "gold", "silver", "peach", "coral", "magenta", "cyan"
        ]
        
        # 2. Comprehensive Clothing Items
        self.items = [
            "shirt", "pants", "dress", "jacket", "skirt", "shoes", "hat", "bag", "t-shirt", "jeans", "raincoat", 
            "tie", "suit", "blazer", "hoodie", "cardigan", "shorts", "leggings", "sneakers", "boots", "scarf", 
            "gloves", "belt", "sweater", "blouse", "coat", "heels", "flats", "sandals", "vest", "jumpsuit", 
            "romper", "polo", "tuxedo", "activewear", "swimwear"
        ]
        
        # 3. Materials and Textures
        self.materials = [
            "denim", "leather", "silk", "cotton", "wool", "linen", "velvet", "satin", "chiffon", "suede", "fleece",
            "lace", "corduroy", "mesh", "knit", "synthetic", "polyester"
        ]
        
        # 4. Patterns and Styles
        self.patterns = [
            "striped", "floral", "checkered", "polka dot", "plaid", "plain", "printed", "embroidered", "distressed",
            "oversized", "slim-fit", "sleeveless", "long-sleeve", "v-neck", "turtleneck", "cropped", "ribbed"
        ]
        
        self.environments = [
            "park", "beach", "street", "office", "indoor", "outdoor", "forest", "city", "room", "garden", "mall", "bench"
        ]
        self.actions = [
            "sitting", "standing", "walking", "running", "jumping", "lying", "leaning", "dancing", "riding", "posing"
        ]

    def parse(self, query: str) -> Dict[str, Any]:
        """Deep parsing of fashion queries with material and pattern detection."""
        query = query.lower()
        
        # 1. Detect Pairs & Complex Attributes
        found_pairs = []
        for c in self.colors:
            for i in self.items:
                if f"{c} {i}" in query: found_pairs.append(f"{c} {i}")
        
        found_materials = [m for m in self.materials if m in query]
        found_patterns = [p for p in self.patterns if p in query]
        found_env = [e for e in self.environments if e in query]
        found_actions = [a for a in self.actions if a in query]
        
        # All items for is_anatomical check
        upper_items = ["shirt", "jacket", "top", "t-shirt", "raincoat", "tie", "suit", "blazer", "hoodie", "cardigan", "sweater", "blouse", "coat", "vest", "polo"]
        lower_items = ["pants", "jeans", "skirt", "shoes", "shorts", "leggings", "sneakers", "boots", "heels", "flats", "sandals"]

        # Build specialized prompts
        action_parts = []
        if found_actions:
            action_parts.append(f"a person {' '.join(found_actions)}")
        
        # Build Fashion descriptor
        fashion_desc = []
        if found_patterns: fashion_desc.append(" ".join(found_patterns))
        if found_materials: fashion_desc.append(" ".join(found_materials))
        
        if found_pairs:
            fashion_desc.append(" and ".join(found_pairs))
        else:
            # Fallback
            colors = [c for c in self.colors if c in query]
            items = [i for i in self.items if i in query]
            if colors and items: fashion_desc.append(f"{colors[0]} {items[0]}")
            elif colors: fashion_desc.append(f"{colors[0]} clothing")
            elif items: fashion_desc.append(f"{' '.join(items)}")

        if fashion_desc:
            desc_str = ", ".join(fashion_desc)
            action_parts.append(f"a person wearing {desc_str}")

        action_prompt = " while ".join(action_parts) if action_parts else ""
            
        return {
            "query": query,
            "pairs": found_pairs,
            "clothing_items": [i for i in self.items if i in query],
            "materials": found_materials,
            "patterns": found_patterns,
            "environment": found_env,
            "actions": found_actions,
            "is_anatomical": any(any(ui in p for ui in upper_items) for p in found_pairs) or \
                             any(any(li in p for li in lower_items) for p in found_pairs) or \
                             any(ui in query for ui in upper_items) or \
                             any(li in query for li in lower_items),
            "scene_prompt": f"a scene in a {' '.join(found_env)}" if found_env else "",
            "action_prompt": action_prompt
        }
