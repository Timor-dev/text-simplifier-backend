Text Simplifier (graduation project)

RUN
  backend:  cd backend ; pip install -r requirements.txt ; uvicorn server:app --port 8000
  frontend: open frontend/index.html in the browser

MODEL
  Unzip text-simplifier-model.zip so the folder text-simplifier-model sits inside backend/ .
  The server loads it automatically (the page footer then says "Fine-tuned model").
  No model folder = demo mode (simple word replacement). USE_BASE_MODEL=1 = plain flan-t5-small, for testing only.

FEATURES
  - Paste text or upload / drag a PDF (text is extracted on the server)
  - Simplify mode (long text is split into chunks)
  - Short bullet points mode (picks the key sentences, then simplifies them)
  - Difficulty score before and after, word counts, reading time
  - Copy and download result
