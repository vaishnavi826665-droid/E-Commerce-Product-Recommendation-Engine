# E-Commerce Product Recommendation Engine
### Lexical + Semantic Matching System

---

## What it does
Recommends the best matching products from a catalog of 20 electronics items for any user query — using two scoring layers combined into one final ranked output.

---

## How it works

```
User Query
    |
    +---> Lexical Scoring  (RapidFuzz word overlap)   ---> score_lex
    |
    +---> Semantic Scoring (TF-IDF + Cosine Sim)      ---> score_sem
    |
    +---> Blend: 0.4 x lexical + 0.6 x semantic       ---> final_score
    |
    +---> Sort all 20 products by final_score          ---> Top 5 Results
```

---

## Product Catalog
20 products across 7 categories:

| Category | Products |
|---|---|
| Audio | Apple AirPods Pro, Sony WH-1000XM5, Samsung Galaxy Buds2 Pro, Bose QuietComfort 45 |
| Phone | Apple iPhone 15 Pro, Samsung Galaxy S24 Ultra, Google Pixel 8 Pro |
| Laptop | Apple MacBook Pro 14, Dell XPS 15 |
| TV | LG OLED C3, Samsung QLED 4K |
| Gaming | Sony PlayStation 5, Xbox Series X, Nintendo Switch OLED |
| Wearable | Apple Watch Series 9, Samsung Galaxy Watch 6, Fitbit Charge 6 |
| Tablet / E-reader | iPad Pro 12.9, Samsung Galaxy Tab S9, Kindle Paperwhite |

---

## Scoring Logic

### Lexical Scoring — word matching
Counts how many query words appear in the product name and tags:
```python
score = (0.50 x name_overlap) + (0.35 x tag_overlap) + (0.15 x category_match)
```

### Semantic Scoring — meaning matching
Converts text to TF-IDF term vectors and measures cosine similarity:
```python
score = cosine_similarity(tf_vector(query), tf_vector(product_text))
```

### Blended Score — final ranking
```python
final_score = (0.4 x lexical) + (0.6 x semantic)
```
Semantic weighted higher because users describe intent, not exact product names.

---

## Results

**Query: "wireless noise cancelling headphones"**

| Rank | Product | Lexical | Semantic | Blended |
|---|---|---|---|---|
| 1 | Sony WH-1000XM5 | 0.350 | 0.812 | 0.627 |
| 2 | Bose QuietComfort 45 | 0.350 | 0.793 | 0.616 |
| 3 | Apple AirPods Pro | 0.175 | 0.756 | 0.524 |
| 4 | Samsung Galaxy Buds2 Pro | 0.175 | 0.743 | 0.516 |
| 5 | Apple MacBook Pro | 0.000 | 0.082 | 0.049 |

MacBook Pro correctly scores near zero — same brand (Apple) but completely different product meaning.

---

## ML Concepts Applied

| Concept | Where Used |
|---|---|
| k-Nearest Neighbors (k-NN) | Semantic scoring — finds closest product vectors to query |
| TF-IDF Vectors | Converts text to numeric word-frequency vectors |
| Cosine Similarity | Distance metric between query and product vectors |
| Weighted Blending | 0.4 × lexical + 0.6 × semantic — manual weight tuning |
| Feature Engineering | Product tags structured as scoring features |

---

## How to Run

### Google Colab (recommended)
Upload `Product_Recommendation_Engine.ipynb` to [colab.research.google.com](https://colab.research.google.com)

### Local
```bash
pip install rapidfuzz
python recommender.py
```

---

## Tools
`Python` · `RapidFuzz` · `TF-IDF` · `Cosine Similarity` · `Google Colab` · `GitHub`

---

## Files
```
├── recommender.py                       # Core scoring engine
├── Product_Recommendation_Engine.ipynb  # Google Colab notebook
└── README.md
```

---

## Author
**Vaishnavi Pabba**  
MS Engineering Management — Northeastern University, Boston MA  
pabba.va@northeastern.edu
