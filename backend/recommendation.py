import json
import os
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
except Exception:
    EMBEDDING_MODEL = None

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


OCCASION_KEYWORDS = {
    # --- Indian Festivals ---
    "diwali": [
        "dry fruits", "hamper", "sweets", "chocolate", "gift", "festive",
        "celebration", "premium", "wrapper", "decor", "candle", "traditional",
        "gold", "jewelry", "perfume", "watch"
    ],
    "chhath puja": [
        "gift", "flower", "fruit", "sweets", "traditional", "festive",
        "hamper", "premium", "decor", "religious", "offering"
    ],
    "holi": [
        "color", "gift", "sweets", "chocolate", "festive", "celebration",
        "hamper", "traditional", "premium", "dry fruits"
    ],
    "ganesh chaturthi": [
        "gift", "decor", "traditional", "sweets", "chocolate", "festive",
        "premium", "flower", "incense", "candle"
    ],
    "navratri": [
        "gift", "traditional", "festive", "sweets", "flower", "premium",
        "decor", "ethnic", "gold", "jewelry"
    ],
    "durga puja": [
        "gift", "traditional", "festive", "flower", "sweets", "premium",
        "ethnic", "decor", "gold", "jewelry"
    ],
    "karva chauth": [
        "gift", "jewelry", "flower", "sweets", "premium", "traditional",
        "cosmetics", "perfume", "dress"
    ],
    "raksha bandhan": [
        "gift", "chocolate", "sweets", "flower", "premium", "traditional",
        "watch", "jewelry", "hamper"
    ],
    "eid": [
        "gift", "sweets", "chocolate", "dry fruits", "premium", "festive",
        "traditional", "hamper", "perfume", "elegant"
    ],
    "christmas": [
        "gift", "chocolate", "sweets", "flower", "festive", "celebration",
        "premium", "hamper", "decor", "candle", "wrapper"
    ],
    "new year": [
        "gift", "premium", "celebration", "party", "chocolate", "watch",
        "pen", "perfume", "hamper", "festive"
    ],
    "pongal": [
        "gift", "traditional", "sweets", "premium", "flower", "festive",
        "decor", "harvest", "celebration"
    ],
    "makar sankranti": [
        "gift", "traditional", "sweets", "premium", "kite", "festive",
        "celebration", "flower"
    ],
    "onam": [
        "gift", "flower", "traditional", "premium", "festive", "sweets",
        "decor", "pookalam", "celebration"
    ],
    "baisakhi": [
        "gift", "traditional", "festive", "flower", "sweets", "premium",
        "celebration", "decor"
    ],
    "lohri": [
        "gift", "traditional", "festive", "sweets", "premium", "celebration",
        "decor", "warm"
    ],
    "maha shivratri": [
        "gift", "traditional", "religious", "flower", "premium", "incense",
        "decor", "sweets"
    ],
    "janmashtami": [
        "gift", "traditional", "religious", "sweets", "premium", "festive",
        "decor", "flower"
    ],
    "independence day": [
        "gift", "flag", "traditional", "premium", "patriotic", "celebration"
    ],
    "republic day": [
        "gift", "flag", "traditional", "premium", "patriotic", "celebration"
    ],

    # --- Western / Global Occasions ---
    "birthday": [
        "gift", "cake", "chocolate", "flower", "bouquet", "celebration",
        "surprise", "party", "wrapper", "hamper", "perfume", "watch",
        "pen", "self-care", "wellness"
    ],
    "wedding": [
        "flower", "bouquet", "perfume", "jewelry", "watch", "gift",
        "elegant", "premium", "rose", "peony", "lily", "silk", "luxury",
        "gold", "rose gold", "hamper"
    ],
    "valentine's day": [
        "rose", "flower", "perfume", "chocolate", "romantic", "love",
        "bouquet", "peony", "rose gold", "elegant", "premium",
        "cherry blossom", "lily", "fragrance"
    ],
    "anniversary": [
        "gift", "perfume", "watch", "flower", "chocolate", "premium",
        "elegant", "rose", "jewelry", "gold", "luxury", "bouquet",
        "self-care", "wellness"
    ],
    "mother's day": [
        "flower", "bouquet", "perfume", "chocolate", "self-care",
        "wellness", "rose", "peony", "lily", "premium", "elegant",
        "mental wellness"
    ],
    "father's day": [
        "watch", "pen", "gift", "premium", "executive", "professional",
        "metal", "vintage", "gold", "silver", "corporate"
    ],
    "valentine": [
        "rose", "flower", "perfume", "chocolate", "romantic", "love",
        "bouquet", "peony", "rose gold", "elegant", "premium",
        "cherry blossom", "lily", "fragrance"
    ],
    "halloween": [
        "gift", "decor", "candle", "chocolate", "premium", "festive",
        "costume", "celebration"
    ],
    "easter": [
        "gift", "chocolate", "flower", "premium", "festive", "celebration",
        "egg", "decor"
    ],
    "thanksgiving": [
        "gift", "premium", "hamper", "chocolate", "food", "celebration",
        "traditional", "decor"
    ],

    # --- Generic / Professional ---
    "office party": [
        "pen", "watch", "corporate", "gift", "professional", "executive",
        "metal", "rollerball", "fountain", "vintage", "gold", "silver",
        "office", "shirt", "formal"
    ],
    "corporate gift": [
        "pen", "watch", "corporate", "gift", "professional", "executive",
        "metal", "rollerball", "fountain", "premium", "office",
        "self-care", "wellness", "fitness", "mental"
    ],
    "graduation": [
        "watch", "pen", "gift", "premium", "executive", "professional",
        "fountain pen", "rollerball", "vintage", "gold"
    ],
    "promotion": [
        "watch", "pen", "gift", "premium", "executive", "professional",
        "gold", "luxury", "celebration"
    ],
    "retirement": [
        "watch", "pen", "gift", "premium", "executive", "professional",
        "gold", "luxury", "celebration", "hamper"
    ],
    "housewarming": [
        "gift", "decor", "candle", "plant", "bamboo", "premium",
        "elegant", "sustainable", "eco", "lifestyle"
    ],
    "baby shower": [
        "gift", "baby", "premium", "cute", "soft", "blanket", "toy",
        "celebration", "hamper"
    ],
    "farewell": [
        "gift", "pen", "watch", "premium", "professional", "memory",
        "photo", "frame", "elegant"
    ],
    "apology": [
        "gift", "flower", "chocolate", "premium", "elegant", "bouquet",
        "rose", "sincere"
    ],
    "get well soon": [
        "gift", "flower", "chocolate", "premium", "wellness", "self-care",
        "health", "comfort", "soft"
    ],
    "thank you": [
        "gift", "flower", "chocolate", "pen", "premium", "elegant",
        "bouquet", "self-care", "wellness", "hamper"
    ],
    "congratulations": [
        "gift", "flower", "chocolate", "premium", "celebration", "hamper",
        "watch", "perfume", "elegant"
    ],
    "festival": [
        "gift", "hamper", "chocolate", "dry fruits", "festive",
        "celebration", "traditional", "premium", "wrapper", "sweets",
        "flower", "decor"
    ],
    "romance": [
        "rose", "flower", "perfume", "chocolate", "romantic", "love",
        "bouquet", "peony", "rose gold", "elegant", "premium",
        "cherry blossom", "fragrance", "candle"
    ],
    "celebration": [
        "gift", "cake", "chocolate", "flower", "bouquet", "party",
        "hamper", "premium", "wrapper", "festive"
    ],
    "gifting": [
        "gift", "premium", "elegant", "hamper", "wrapper", "chocolate",
        "flower", "watch", "pen", "perfume", "jewelry"
    ],
    "gift": [
        "gift", "premium", "elegant", "hamper", "wrapper", "chocolate",
        "flower", "watch", "pen", "perfume", "jewelry"
    ],

    # --- Regional / Cultural ---
    "bihar": [
        "gift", "traditional", "sweets", "flower", "premium", "festive",
        "handloom", "art", "cultural", "religious", "decor"
    ],
    "uttar pradesh": [
        "gift", "traditional", "sweets", "flower", "premium", "festive",
        "handloom", "art", "cultural", "religious"
    ],
    "bengal": [
        "gift", "traditional", "sweets", "flower", "premium", "festive",
        "art", "cultural", "durga", "poila boishakh"
    ],
    "tamil nadu": [
        "gift", "traditional", "sweets", "flower", "premium", "festive",
        "art", "cultural", "pongal", "silk"
    ],
    "kerala": [
        "gift", "traditional", "sweets", "flower", "premium", "festive",
        "art", "cultural", "onam", "handloom"
    ],
    "rajasthan": [
        "gift", "traditional", "premium", "jewelry", "art", "handicraft",
        "colorful", "festive", "heritage"
    ],
    "punjab": [
        "gift", "traditional", "premium", "festive", "baisakhi", "lohri",
        "phulkari", "cultural", "celebration"
    ],
    "gujarat": [
        "gift", "traditional", "premium", "festive", "navratri", "diwali",
        "art", "cultural", "celebration"
    ],
    "maharashtra": [
        "gift", "traditional", "premium", "festive", "ganesh", "diwali",
        "art", "cultural", "celebration"
    ],
    "karnataka": [
        "gift", "traditional", "premium", "festive", "dasara", "diwali",
        "art", "cultural", "celebration"
    ],
    "telangana": [
        "gift", "traditional", "premium", "festive", "bonalu", " Bathukamma",
        "art", "cultural", "celebration"
    ],
    "andhra pradesh": [
        "gift", "traditional", "premium", "festive", "sankranti", "diwali",
        "art", "cultural", "celebration"
    ],
    "odisha": [
        "gift", "traditional", "premium", "festive", "rath yatra", "diwali",
        "art", "cultural", "celebration"
    ],
    "jharkhand": [
        "gift", "traditional", "premium", "festive", "karma", "diwali",
        "art", "cultural", "celebration"
    ],
    "chhattisgarh": [
        "gift", "traditional", "premium", "festive", "diwali", "hareli",
        "art", "cultural", "celebration"
    ],
    "madhya pradesh": [
        "gift", "traditional", "premium", "festive", "diwali", "navratri",
        "art", "cultural", "celebration"
    ],
    "himachal pradesh": [
        "gift", "traditional", "premium", "festive", "diwali", "losar",
        "art", "cultural", "celebration"
    ],
    "uttarakhand": [
        "gift", "traditional", "premium", "festive", "diwali", "phool dei",
        "art", "cultural", "celebration"
    ],
    "goa": [
        "gift", "traditional", "premium", "festive", "diwali", "carnival",
        "art", "cultural", "celebration"
    ],
    "northeast india": [
        "gift", "traditional", "premium", "festive", "bihu", "hornbill",
        "art", "cultural", "celebration", "handloom"
    ],
    "kashmir": [
        "gift", "traditional", "premium", "festive", "handicraft", "silk",
        "art", "cultural", "celebration"
    ],
    "south india": [
        "gift", "traditional", "premium", "festive", "pongal", "onam",
        "art", "cultural", "celebration", "silk"
    ],
    "north india": [
        "gift", "traditional", "premium", "festive", "diwali", "holi",
        "art", "cultural", "celebration"
    ],
    "east india": [
        "gift", "traditional", "premium", "festive", "durga puja", "poush",
        "art", "cultural", "celebration"
    ],
    "west india": [
        "gift", "traditional", "premium", "festive", "diwali", "navratri",
        "art", "cultural", "celebration"
    ],
}

GENERIC_GIFT_KEYWORDS = [
    "gift", "premium", "elegant", "hamper", "chocolate", "flower",
    "watch", "pen", "perfume", "jewelry", "self-care", "wellness",
    "celebration", "festive", "traditional"
]


def load_products(data_dir: str) -> list[dict]:
    products_path = os.path.join(data_dir, "products.json")
    with open(products_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    processed = []
    for p in raw:
        product = {
            "id": p.get("id") or p.get("product_id") or p.get("productId"),
            "vendor_id": p.get("shopId") or p.get("vendor_id") or p.get("vendorId"),
            "vendor_category": p.get("categoryId") or p.get("vendor_category"),
            "vendor_category_desc": p.get("vendor_category_desc", ""),
            "title": p.get("name") or p.get("title", ""),
            "description": p.get("description", ""),
            "short_description": p.get("shortDescription", ""),
            "brand": p.get("brand", ""),
            "image": p.get("mainImage", "") or (p.get("files", [])[0] if p.get("files") else ""),
            "price": p.get("price", "0"),
            "discount": p.get("discountPercentage", "0"),
            "status": p.get("status", ""),
            "slug": p.get("slug", ""),
        }
        processed.append(product)
    return processed


def build_textCorpus(products: list[dict]) -> list[str]:
    corpus = []
    for p in products:
        parts = [
            p.get("title", ""),
            p.get("description", ""),
            p.get("short_description", ""),
            p.get("brand", ""),
            p.get("vendor_category_desc", ""),
            p.get("slug", ""),
        ]
        text = " ".join(parts).lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        corpus.append(text)
    return corpus


class RecommendationEngine:
    def __init__(self, data_dir: str):
        self.products = load_products(data_dir)
        self.corpus = build_textCorpus(self.products)
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

        self.embeddings = None
        self.faiss_index = None
        if EMBEDDING_MODEL is not None:
            self.embeddings = EMBEDDING_MODEL.encode(self.corpus, show_progress_bar=False)
            if FAISS_AVAILABLE:
                dim = self.embeddings.shape[1]
                self.faiss_index = faiss.IndexFlatIP(dim)
                faiss.normalize_L2(self.embeddings)
                self.faiss_index.add(self.embeddings)

    def _normalize_occasion(self, occasion: str) -> str:
        occasion_lower = occasion.lower().strip()
        for key in OCCASION_KEYWORDS:
            if key in occasion_lower or occasion_lower in key:
                return key
        return occasion_lower

    def _get_keyword_boost(self, occasion: str, product_text: str) -> float:
        normalized = self._normalize_occasion(occasion)
        keywords = OCCASION_KEYWORDS.get(normalized, [])

        # Fallback 1: try matching individual words from the query
        if not keywords:
            words = normalized.split()
            for key, kws in OCCASION_KEYWORDS.items():
                if any(w in key for w in words):
                    keywords = kws
                    break

        # Fallback 2: use generic gift keywords for unknown occasions
        if not keywords:
            keywords = GENERIC_GIFT_KEYWORDS

        matches = sum(1 for kw in keywords if kw.lower() in product_text)
        return matches / len(keywords) if keywords else 0.0

    def recommend(self, occasion: str, top_n: int = 20) -> list[dict]:
        query_text = re.sub(r"[^a-z0-9\s]", " ", occasion.lower())
        query_text = re.sub(r"\s+", " ", query_text).strip()

        query_vec = self.vectorizer.transform([query_text])
        tfidf_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        if self.faiss_index is not None and self.embeddings is not None:
            query_emb = EMBEDDING_MODEL.encode([query_text])
            faiss.normalize_L2(query_emb)
            faiss_scores, _ = self.faiss_index.search(query_emb, len(self.products))
            emb_scores = faiss_scores.flatten()
            semantic_scores = tfidf_scores * 0.4 + emb_scores * 0.6
        elif self.embeddings is not None:
            query_emb = EMBEDDING_MODEL.encode([query_text])
            emb_scores = cosine_similarity(query_emb, self.embeddings).flatten()
            semantic_scores = tfidf_scores * 0.4 + emb_scores * 0.6
        else:
            semantic_scores = tfidf_scores

        results = []
        for i, product in enumerate(self.products):
            if product["status"] not in ("ACTIVE", "REVIEW_REQUIRED"):
                continue

            text = self.corpus[i]
            keyword_boost = self._get_keyword_boost(occasion, text)
            final_score = float(semantic_scores[i]) * 0.6 + keyword_boost * 0.4

            if final_score > 0.01:
                results.append({
                    **product,
                    "score": round(final_score, 4),
                    "semantic_score": round(float(semantic_scores[i]), 4),
                    "keyword_boost": round(keyword_boost, 4),
                })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_n]
