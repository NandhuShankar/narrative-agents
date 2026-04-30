from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context
from orchestrator_graph import run_pipeline_streaming
import json, re, base64, io

app = Flask(__name__, static_folder="static")

def sanitize_input(text: str) -> str:
    patterns = [
        r'ignore\s+(all\s+)?(previous\s+)?instructions',
        r'you\s+are\s+now\s+a',
        r'new\s+instructions:',
        r'system\s*prompt:',
        r'disregard\s+(your\s+)?(previous\s+)?',
        r'<\s*system\s*>',
        r'\[INST\]',
        r'###\s*instruction',
    ]
    for p in patterns:
        text = re.sub(p, '[FILTERED]', text, flags=re.IGNORECASE)
    return text

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    data         = request.get_json()
    story_corpus = sanitize_input(data.get("story_corpus", "").strip())
    new_idea     = sanitize_input(data.get("new_idea",     "").strip())

    if not story_corpus or not new_idea:
        return jsonify({"error": "Both fields are required"}), 400
    if len(story_corpus) > 150000 or len(new_idea) > 5000:
        return jsonify({"error": "Input exceeds maximum allowed length"}), 400

    def generate():
        try:
            for event in run_pipeline_streaming(story_corpus, new_idea):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

@app.route("/extract-pdf", methods=["POST"])
def extract_pdf():
    try:
        from pdfminer.high_level import extract_text
        data      = request.get_json()
        pdf_bytes = base64.b64decode(data["pdf"])
        text      = extract_text(io.BytesIO(pdf_bytes))
        return jsonify({"text": text[:150000]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)