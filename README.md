# India Travel RAG Chatbot

A retrieval-augmented chatbot that answers questions about tourist places in India, such as "free temples in Karnataka" or "best beaches in Goa", using only a dataset of 325 places. It retrieves the matching places first, then an LLM writes the answer from them and cites them as [1], [2], and so on. Without an API key it still works and returns the retrieved places directly.

## How it works

1. **Data** (`travelbot/data.py`): each row of `data/places.csv` (name, city, state, zone, type, significance, Google rating, entry fee, time needed, best time to visit, weekly off) becomes a document. Loading also cleans the data: it fixes the "Maharastra" misspelling and normalises the "best time" values.
2. **Hybrid retrieval** (`travelbot/retriever.py`): the question is parsed for filters (state or city, region such as "south India", place type, significance, "free"). The places that pass the filters are ranked by TF-IDF cosine similarity, with Google rating as a tie-breaker, and as a bigger factor for "best" or "top" questions. If no place satisfies every filter, the least important filters are dropped first and the location is kept, and the answer says what was relaxed.
3. **Grounded generation** (`travelbot/rag.py`, `travelbot/llm.py`): the top places are passed to an LLM as numbered context, with instructions to answer only from that context and to cite it. The client works with any OpenAI-compatible API. If the LLM call fails or no key is set, the bot returns the retrieved places instead.
4. **API and UI** (`travelbot/api.py`): FastAPI serves a small chat page at `/`, `POST /chat` and `GET /health`.

## Retrieval evaluation

`python -m eval.eval_retrieval` scores 29 questions. Ground truth comes from the dataset's own fields; for example, "free temples in Karnataka" counts a result as correct if its state is Karnataka, its type is Temple and its entry is free.

| Retriever | Precision@5 | Top result correct |
|---|---|---|
| Hybrid (filters + TF-IDF) | 0.98 | 100% |
| TF-IDF only | 0.61 | 55% |

The questions were written while developing the filter rules, so these numbers are optimistic. They show that the filters matter for this structured data, not how well the bot handles phrasing it hasn't seen. One question ("shopping in Delhi") is skipped because the dataset has no correct answer for it.

## Run it

```bash
git clone https://github.com/LekhanaAL/chatbot.git
cd chatbot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: enable LLM answers (any OpenAI-compatible provider)
export LLM_API_KEY=...                       # or OPENAI_API_KEY
export LLM_MODEL=gpt-4o-mini                 # default
# For Google Gemini instead:
# export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
# export LLM_MODEL=<a current Gemini model name>

uvicorn travelbot.api:app --reload          # open http://localhost:8000
python -m travelbot.cli "historical forts in Rajasthan"
pytest -q
```

Example request:

```bash
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"message": "free temples in Karnataka", "top_k": 3}'
```

The response contains `answer`, `mode` (`llm` or `retrieval-only`), the `filters` read from the question, and the `sources` used.

## Limitations

- The dataset has 325 places and structured fields only. There are no descriptions, history, opening hours or travel directions, so the bot can't answer those questions and is told not to guess.
- Filters rely on matching names and a short list of synonyms, so unusual phrasings or misspellings of place names can be missed.
- Ratings and fees come from the dataset and may be out of date.

## History

Version 1 (April 2024) was a keyword-matching Flask bot with some TF-IDF classifier experiments. This version replaces it with the retrieval-augmented design above; the old code is in the git history.

## License

MIT, see [LICENSE](LICENSE).
