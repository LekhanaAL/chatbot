"""Hybrid retrieval: filters read from the question, then TF-IDF similarity ranking.

The dataset is structured (state, city, type, significance, fee, rating), so a question like
"free temples in Karnataka" is answered best by first applying the filters it implies and then
ranking what is left by text similarity. Filters only narrow the results when they match
something; if they would remove everything, retrieval falls back to the full dataset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import Place

# Plural or informal words people use, mapped to the dataset's place types.
TYPE_SYNONYMS = {
    "temples": "Temple", "shrine": "Temple", "beaches": "Beach", "forts": "Fort", "lakes": "Lake",
    "palaces": "Palace", "museums": "Museum", "waterfalls": "Waterfall", "falls": "Waterfall",
    "parks": "Park", "national parks": "National Park", "wildlife sanctuary": "Wildlife Sanctuary",
    "sanctuaries": "Wildlife Sanctuary", "caves": "Cave", "monuments": "Monument", "gardens": "Botanical Garden",
    "hill station": "Hill", "hills": "Hill", "zoo": "Zoo", "churches": "Church", "mosques": "Mosque",
}
SIGNIFICANCE_SYNONYMS = {
    "history": "Historical", "historic": "Historical", "religion": "Religious", "spiritual": "Religious",
    "pilgrimage": "Religious", "nature": "Nature", "wildlife": "Wildlife", "animals": "Wildlife",
    "culture": "Cultural", "shopping": "Shopping", "scenic": "Scenic", "fun": "Recreational",
}
ZONE_SYNONYMS = {
    "south india": "Southern", "southern india": "Southern", "north india": "Northern", "northern india": "Northern",
    "east india": "Eastern", "eastern india": "Eastern", "west india": "Western", "western india": "Western",
    "central india": "Central", "northeast india": "North Eastern", "north east india": "North Eastern",
    "north-east india": "North Eastern", "northeastern india": "North Eastern",
}
FREE_WORDS = re.compile(r"\b(free|no (entry|entrance) fee|without (a )?fee|zero fee)\b")
TOP_WORDS = re.compile(r"\b(best|top|highest[- ]rated|most popular|must[- ]see|famous)\b")


@dataclass
class Filters:
    states: set[str] = field(default_factory=set)
    cities: set[str] = field(default_factory=set)
    zones: set[str] = field(default_factory=set)
    types: set[str] = field(default_factory=set)
    significance: set[str] = field(default_factory=set)
    free_only: bool = False
    wants_top: bool = False
    relaxed: list[str] = field(default_factory=list)  # filters dropped because nothing matched them

    def describe(self) -> dict:
        return {k: sorted(v) if isinstance(v, set) else v for k, v in self.__dict__.items() if v}


@dataclass
class Result:
    place: Place
    score: float


def _contains(text: str, phrase: str) -> bool:
    return re.search(rf"\b{re.escape(phrase.lower())}s?\b", text) is not None


class HybridRetriever:
    def __init__(self, places: list[Place]):
        self.places = places
        self.vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
        )
        self.matrix = self.vectorizer.fit_transform([p.text for p in places])
        self._states = {p.state for p in places}
        self._cities = {p.city for p in places}
        self._zones = {p.zone for p in places}
        self._types = {p.type for p in places}
        self._significance = {p.significance for p in places}

    def parse_filters(self, query: str) -> Filters:
        q = query.lower()
        f = Filters()
        f.states = {s for s in self._states if _contains(q, s)}
        # A city that shares its name with a state (e.g. Delhi) counts once, as the state.
        f.cities = {c for c in self._cities if _contains(q, c) and c not in f.states}
        zq = q  # match longer region names first so "north east india" doesn't also match "east india"
        for word in sorted(ZONE_SYNONYMS, key=len, reverse=True):
            if _contains(zq, word) and ZONE_SYNONYMS[word] in self._zones:
                f.zones.add(ZONE_SYNONYMS[word])
                zq = re.sub(rf"\b{re.escape(word)}\b", " ", zq)
        f.types = {t for t in self._types if _contains(q, t)}
        f.types |= {t for word, t in TYPE_SYNONYMS.items() if _contains(q, word) and t in self._types}
        f.significance = {s for s in self._significance if _contains(q, s)}
        f.significance |= {s for word, s in SIGNIFICANCE_SYNONYMS.items() if _contains(q, word)}
        f.free_only = bool(FREE_WORDS.search(q))
        f.wants_top = bool(TOP_WORDS.search(q))
        return f

    def _checks(self, f: Filters) -> dict:
        return {
            "location": (f.states | f.cities, lambda p: p.state in f.states or p.city in f.cities),
            "zone": (f.zones, lambda p: p.zone in f.zones),
            "type": (f.types, lambda p: p.type in f.types),
            "significance": (f.significance, lambda p: p.significance in f.significance),
            "free entry": ({True} if f.free_only else set(), lambda p: p.entrance_fee_inr == 0),
        }

    def _mask(self, f: Filters, skip: set[str]) -> np.ndarray:
        mask = np.ones(len(self.places), dtype=bool)
        for name, (active, test) in self._checks(f).items():
            if active and name not in skip:
                mask &= np.array([test(p) for p in self.places])
        return mask

    # When the filters together match nothing, drop the least important ones first and keep the
    # location for as long as possible, since "in Kerala" is usually the core of the question.
    RELAX_ORDER = ["significance", "free entry", "type", "zone", "location"]

    def search(self, query: str, k: int = 5) -> tuple[list[Result], Filters]:
        f = self.parse_filters(query)
        sims = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        skip: set[str] = set()
        mask = self._mask(f, skip)
        active = {name for name, (values, _) in self._checks(f).items() if values}
        for name in self.RELAX_ORDER:
            if mask.any():
                break
            if name in active:
                skip.add(name)
                f.relaxed.append(name)
                mask = self._mask(f, skip)
        # Ratings break ties and, for "best/top" questions, carry real weight.
        ratings = np.array([p.rating for p in self.places])
        prior = (ratings - 4.0) * (0.15 if f.wants_top else 0.02)
        scores = np.where(mask, sims + prior, -np.inf)
        order = [i for i in np.argsort(-scores) if np.isfinite(scores[i])][:k]
        # A question naming one place ("Tell me about the Taj Mahal") gives one strong match;
        # weaker results far below it are noise, so drop them.
        if order and scores[order[0]] >= 0.5:
            order = [i for i in order if scores[i] >= 0.5 * scores[order[0]]]
        return [Result(self.places[i], float(scores[i])) for i in order], f
