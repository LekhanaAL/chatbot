"""Evaluate retrieval against ground truth defined by the dataset's own fields.

Each case is a natural-language question plus a rule saying which places are correct answers
(for example: state is Karnataka, type is Temple and entry is free). Two metrics:

  precision@k  share of the top k results that satisfy the rule (k is capped at the number of
               correct places, so a question with only 2 correct answers is scored out of 2)
  hit@1        whether the first result is correct

The hybrid retriever is compared with plain TF-IDF ranking over the same documents.
Run:  python -m eval.eval_retrieval
"""

from __future__ import annotations

import numpy as np

from travelbot.data import load_places
from travelbot.retriever import HybridRetriever

K = 5


def name(n):
    return lambda p: p.name == n


def where(state=None, city=None, type_=None, significance=None, free=None, zone=None):
    def rule(p):
        return ((state is None or p.state in ([state] if isinstance(state, str) else state))
                and (city is None or p.city == city)
                and (type_ is None or p.type in ([type_] if isinstance(type_, str) else type_))
                and (significance is None or p.significance == significance)
                and (free is None or (p.entrance_fee_inr == 0) == free)
                and (zone is None or p.zone == zone))
    return rule


CASES = [
    ("Tell me about the Taj Mahal", name("Taj Mahal")),
    ("What is Hawa Mahal like?", name("Hawa Mahal")),
    ("Is Qutub Minar worth visiting?", name("Qutub Minar")),
    ("Gateway of India details", name("Gateway of India")),
    ("Info on Mysore Palace", name("Mysore Palace")),
    ("Golden Temple Amritsar", name("Golden Temple (Harmandir Sahib)")),
    ("free temples in Karnataka", where(state="Karnataka", type_=["Temple", "Temples"], free=True)),
    ("which beaches should I see in Goa", where(state="Goa", type_="Beach")),
    ("historical forts in Rajasthan", where(state="Rajasthan", type_="Fort")),
    ("museums in Delhi", where(state="Delhi", type_="Museum")),
    ("places to visit in Mumbai", where(city="Mumbai")),
    ("what can I see in Jaipur", where(city="Jaipur")),
    ("wildlife sanctuaries in Madhya Pradesh", where(state="Madhya Pradesh", significance="Wildlife")),
    ("lakes in Ladakh", where(state="Ladakh", type_="Lake")),
    ("palaces in Rajasthan", where(state="Rajasthan", type_="Palace")),
    ("religious places in Uttar Pradesh", where(state="Uttar Pradesh", significance="Religious")),
    ("spiritual places in Varanasi", where(city="Varanasi", significance="Religious")),
    ("temples in Tamil Nadu", where(state="Tamil Nadu", type_=["Temple", "Temples"])),
    ("beaches in Kerala", where(state="Kerala", type_="Beach")),
    ("national parks in India", where(type_="National Park")),
    ("waterfalls to visit", where(type_="Waterfall")),
    ("free places to visit in Kolkata", where(city="Kolkata", free=True)),
    ("temples in east india", where(zone="Eastern", type_=["Temple", "Temples"])),
    ("forts in south india", where(zone="Southern", type_="Fort")),
    ("nature spots in Himachal Pradesh", where(state="Himachal Pradesh", significance="Nature")),
    ("caves to explore in Maharashtra", where(state="Maharashtra", type_="Cave")),
    ("shopping in Delhi", where(state="Delhi", significance="Shopping")),
    ("free beaches in Goa", where(state="Goa", type_="Beach", free=True)),
    ("monuments in Agra", where(city="Agra")),
    ("hill stations", where(type_=["Hill", "Hill Station"])),
]


def tfidf_only(retriever: HybridRetriever, query: str, k: int):
    sims = (retriever.matrix @ retriever.vectorizer.transform([query]).T).toarray().ravel()
    return [retriever.places[i] for i in np.argsort(-sims)[:k]]


def score(ranked, rule, n_relevant):
    if n_relevant == 0:
        return None
    cutoff = min(K, n_relevant)
    return (sum(rule(p) for p in ranked[:cutoff]) / cutoff, float(rule(ranked[0])))


def main() -> None:
    places = load_places()
    r = HybridRetriever(places)
    rows, skipped = [], []
    for query, rule in CASES:
        n_rel = sum(rule(p) for p in places)
        if n_rel == 0:
            skipped.append(query)
            continue
        hybrid = score([x.place for x in r.search(query, K)[0]], rule, n_rel)
        base = score(tfidf_only(r, query, K), rule, n_rel)
        rows.append((query, n_rel, hybrid, base))

    print(f"{'question':45s} {'#ok':>4s}  hybrid P@k  tfidf P@k")
    for q, n, h, b in rows:
        print(f"{q:45s} {n:4d}  {h[0]:9.2f}  {b[0]:9.2f}")
    hp = np.mean([h[0] for _, _, h, _ in rows]); bp = np.mean([b[0] for _, _, _, b in rows])
    hh = np.mean([h[1] for _, _, h, _ in rows]); bh = np.mean([b[1] for _, _, _, b in rows])
    print(f"\n{len(rows)} questions" + (f" ({len(skipped)} skipped, no correct place in data: {skipped})" if skipped else ""))
    print(f"mean precision@{K}: hybrid {hp:.3f} vs TF-IDF only {bp:.3f}")
    print(f"hit@1:             hybrid {hh:.3f} vs TF-IDF only {bh:.3f}")


if __name__ == "__main__":
    main()
