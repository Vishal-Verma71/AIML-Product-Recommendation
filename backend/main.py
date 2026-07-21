import os
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from recommendation import RecommendationEngine

app = FastAPI(title="Occasion-Based Product Recommendation API")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..")
engine = RecommendationEngine(DATA_DIR)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")


@app.get("/api/recommend")
def recommend(occasion: str = Query(..., min_length=1), top_n: int = Query(20, ge=1, le=50)):
    results = engine.recommend(occasion, top_n=top_n)
    return {
        "occasion": occasion,
        "count": len(results),
        "products": results,
    }


@app.get("/api/occasions")
def get_occasions():
    from recommendation import OCCASION_KEYWORDS
    return {"occasions": list(OCCASION_KEYWORDS.keys())}


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
