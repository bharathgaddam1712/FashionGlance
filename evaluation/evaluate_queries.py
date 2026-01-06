import logging
import time
from retriever.retrieval_pipeline import RetrievalPipeline
from utils.visualization import Visualizer
import json

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    pipeline = RetrievalPipeline()
    visualizer = Visualizer()

    queries = [
        "A person in a bright yellow raincoat",
        "Professional business attire inside a modern office",
        "Someone wearing a blue shirt sitting on a park bench",
        "Casual weekend outfit for a city walk",
        "A red tie and a white shirt in a formal setting"
    ]

    print("\n" + "="*50)
    print("FASHION RETRIEVAL EVALUATION")
    print("="*50 + "\n")

    report = []

    for idx, q in enumerate(queries):
        logger.info(f"Evaluating Query {idx+1}: {q}")
        
        # Run full pipeline
        start = time.time()
        results = pipeline.search(q)
        duration = (time.time() - start) * 1000
        
        # Compare against baseline (Stage 1 only)
        # We can extract the 'original_score' sorting from results
        baseline_results = sorted(results['results'], key=lambda x: x.get('original_score', 0), reverse=True)

        print(f"Query: {q}")
        print(f"Total Latency: {results['latency_ms']:.2f} ms")
        print(f"Breakdown: {results['breakdown']}")
        print(f"Top Result Score: {results['results'][0]['score']:.4f}" if results['results'] else "No results")
        print("-" * 30)

        # Save visualization for each query
        visualizer.display_results(q, results['results'], save_path=f"evaluation/query_{idx+1}_results.png")
        
        report.append({
            "query": q,
            "latency": results['latency_ms'],
            "breakdown": results['breakdown'],
            "top_score": results['results'][0]['score'] if results['results'] else 0
        })

    # Summary Report
    avg_latency = sum(r['latency'] for r in report) / len(report)
    print(f"\nAverage Latency: {avg_latency:.2f} ms")
    
    with open("evaluation/report.json", "w") as f:
        json.dump(report, f, indent=4)
        
    logger.info("Evaluation complete. Results saved to evaluation/ directory.")

if __name__ == "__main__":
    main()
