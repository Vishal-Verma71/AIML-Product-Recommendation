# Occasion-Based Product Recommendation System

An AI-powered recommendation engine that suggests relevant products from a catalog based on user-entered occasions (e.g., "Birthday", "Wedding", "Diwali").

## Tech Stack

| Component | Technology |
|---|---|
| Backend | Python 3.10+, FastAPI |
| Frontend | HTML5, CSS3, Vanilla JS |
| Recommendation Engine | TF-IDF + Sentence-Transformers Embeddings + FAISS Vector Search + Keyword Scoring |
| Server | Uvicorn |

## Project Structure

```
AIML_Product _Recommendation/
├── backend/
│   ├── main.py              # FastAPI server + static file serving
│   ├── recommendation.py    # TF-IDF + keyword hybrid engine
│   └── requirements.txt     # Python dependencies
├── frontend/
│   ├── index.html           # Main UI
│   ├── style.css            # Styling (dark theme, responsive)
│   └── script.js            # Frontend fetch + render logic
├── products.json            # Product catalog
└── README.md
```

## Setup Instructions

### 1. Install Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Run the server

```bash
cd backend
python main.py
```

The app will start at **http://127.0.0.1:8000**

### 3. Open in browser

Navigate to `http://127.0.0.1:8000` — the frontend loads automatically.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/recommend?occasion=Birthday` | Get ranked product recommendations |
| GET | `/api/occasions` | List all supported occasion keywords |
| GET | `/` | Serve the frontend UI |

## Recommendation Approach

### Hybrid: TF-IDF + Sentence-Transformers Embeddings + FAISS Vector Search + Keyword Boost

The engine uses a multi-layer scoring system:

**Layer 1 — TF-IDF Cosine Similarity (24% weight)**
- All product texts (title + description + brand + category) are vectorized using TF-IDF with bigrams
- Captures term-level relevance between query and products

**Layer 2 — Semantic Embeddings via FAISS (36% weight)**
- Uses `all-MiniLM-L6-v2` model from HuggingFace to generate dense semantic vectors
- FAISS IndexFlatIP enables fast approximate nearest neighbor search
- Captures meaning and context beyond keyword matching
- Falls back to TF-IDF-only if model fails to load

**Layer 3 — Keyword Boost (40% weight)**
- A curated dictionary maps occasions to relevant keywords (e.g., "Birthday" → gift, cake, chocolate, flower, celebration)
- Products containing more matching keywords receive a higher boost score

**Final Score = (0.24 × tfidf_similarity) + (0.36 × faiss_embedding_score) + (0.40 × keyword_boost)**

### Why This Approach?

| Consideration | Decision |
|---|---|
| Dataset size (~30 products) | TF-IDF is sufficient; no need for heavy transformer models |
| Offline capability | No external API dependencies; runs fully locally |
| Speed | Sub-millisecond inference per query |
| Accuracy | Keyword boost compensates for TF-IDF's weakness with short queries |
| Simplicity | Clean, maintainable code; easy to extend with new occasions |

### Alternative Approaches Considered

1. **Sentence-Transformers (embeddings)** — More accurate but requires PyTorch + 500MB model download. Overkill for this dataset size.
2. **LLM-assisted scoring** — Best accuracy but introduces API costs, latency, and external dependencies.
3. **Pure keyword matching** — Too rigid; misses synonyms and contextual relevance.

## UI Features

- Dark theme with gradient accents
- Responsive design (mobile + desktop)
- Quick suggestion chips for popular occasions
- Product cards with image, title, brand, description, price, and match score
- Sort by relevance, price low, or price high
- Loading animation and empty state handling
- Smooth scroll and card entrance animations

## Usage

1. Type an occasion in the search bar (or click a suggestion chip)
2. Press Enter or click Search
3. Browse the ranked product recommendations
4. Sort results using the controls above the grid

## AI Assistance Disclosure

This project was developed with the assistance of AI coding tools as permitted under the assignment guidelines. Specifically:

- **Claude (Anthropic)** was used for architecture brainstorming, code scaffolding, and debugging support
- All design decisions (TF-IDF + keyword hybrid, FastAPI choice, UI layout) were made by the developer with AI providing implementation guidance
- The occasion-keyword mappings were manually curated and refined based on the product catalog analysis
- The frontend design and styling were custom-built to meet the project requirements

The developer reviewed, tested, and validated all code before submission.
