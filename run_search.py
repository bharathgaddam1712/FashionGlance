import sys
import os
from retriever.retrieval_pipeline import RetrievalPipeline
import json

def main():
    if len(sys.argv) < 2:
        query = "Someone wearing a blue shirt sitting on a park bench"
    else:
        query = " ".join(sys.argv[1:])

    print(f"\nRunning compositional search for: '{query}'...")
    
    try:
        pipeline = RetrievalPipeline()
        results = pipeline.search(query)
        
        print("\n" + "="*80)
        print(f"RESULTS FOR: {query}")
        print("="*80)
        print(f"Total Latency: {results['latency_ms']:.2f} ms")
        print(f"Environment: {results['parsed']['environment']}")
        print(f"Actions: {results['parsed']['actions']}")
        print("-" * 80)
        
        if not results['results']:
            print("No results found (Check scene similarity threshold).")
        else:
            for idx, res in enumerate(results['results']):
                print(f"{idx+1}. Path: {res['payload']['path']}")
                print(f"   Final Weighted Score: {res['score']:.4f}")
                sims = res.get('similarities', {})
                print(f"   [Breakdown] Global: {sims.get('global', 0):.4f} | Scene: {sims.get('scene', 0):.4f} | Action: {sims.get('action', 0):.4f}")
                print("-" * 50)
                
    except Exception as e:
        print(f"Error during retrieval: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    os.environ["PYTHONPATH"] = "."
    main()
