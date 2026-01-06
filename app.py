from flask import Flask, request, jsonify, render_template, send_from_directory
from retriever.retrieval_pipeline import RetrievalPipeline
import os
import logging

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Cleanup lock file if it exists before starting
lock_file = "qdrant_db/.lock"
if os.path.exists(lock_file):
    try:
        os.remove(lock_file)
        print(f"Removed stale lock: {lock_file}")
    except:
        pass

# Initialize the pipeline once
pipeline = RetrievalPipeline()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    data = request.json
    query = data.get('query', '')
    
    if not query:
        return jsonify({"error": "No query provided"}), 400
    
    try:
        logger.info(f"Searching for: {query}")
        results = pipeline.search(query)
        return jsonify(results)
    except Exception as e:
        logger.error(f"Search error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/dataset/<path:filename>')
def serve_image(filename):
    return send_from_directory('Dataset', filename)

if __name__ == '__main__':
    # Ensure templates directory exists
    os.makedirs('templates', exist_ok=True)
    
    # CRITICAL: Disable reloader because it starts two processes, 
    # both trying to grab the Qdrant local lock.
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
