"""Load the Indian places dataset and turn each row into a searchable document."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "places.csv"


@dataclass(frozen=True)
class Place:
    id: int
    name: str
    city: str
    state: str
    zone: str
    type: str
    significance: str
    rating: float
    review_count_lakhs: float
    entrance_fee_inr: int
    hours_needed: float
    best_time: str
    weekly_off: str | None
    dslr_allowed: bool
    airport_within_50km: bool
    established: str
    text: str = field(repr=False)

    def summary(self) -> str:
        fee = "free entry" if self.entrance_fee_inr == 0 else f"entry ₹{self.entrance_fee_inr}"
        parts = [
            f"{self.name} ({self.type.lower()}, {self.significance.lower()}) in {self.city}, {self.state}",
            f"rated {self.rating:.1f}/5",
            fee,
            f"about {self.hours_needed:g} h to visit",
            f"best time: {self.best_time.lower()}",
        ]
        if self.weekly_off:
            parts.append(f"closed on {self.weekly_off}")
        return "; ".join(parts) + "."


# Spelling fixes for the source data, so questions typed correctly still match.
STATE_FIXES = {"Maharastra": "Maharashtra"}


def _clean_state(value) -> str:
    value = str(value).strip()
    return STATE_FIXES.get(value, value)


def _clean_best_time(value: str) -> str:
    value = str(value).strip()
    return "Anytime" if value in {"All", "Anytime"} else value


def _clean_weekly_off(value) -> str | None:
    if pd.isna(value):
        return None
    value = str(value).strip()
    # The dataset has one stray "Yes"; it is not a weekday, so it carries no usable information.
    return value if value not in {"", "None", "Yes"} else None


def _document_text(row) -> str:
    """Text that retrieval matches against: names and categories repeated so they weigh more."""
    fee = "free entry no entrance fee" if int(row["Entrance Fee in INR"]) == 0 else "paid entry"
    return " ".join(
        str(x)
        for x in [
            row["Name"], row["Name"], row["Type"], row["Type"], row["Significance"],
            row["City"], _clean_state(row["State"]), row["Zone"], "India", fee,
            f"best time {_clean_best_time(row['Best Time to visit'])}",
        ]
    )


def load_places(csv_path: str | Path = DEFAULT_CSV) -> list[Place]:
    df = pd.read_csv(csv_path)
    places = []
    for i, row in df.reset_index(drop=True).iterrows():
        places.append(
            Place(
                id=int(i),
                name=str(row["Name"]).strip(),
                city=str(row["City"]).strip(),
                state=_clean_state(row["State"]),
                zone=str(row["Zone"]).strip(),
                type=str(row["Type"]).strip(),
                significance=str(row["Significance"]).strip(),
                rating=float(row["Google review rating"]),
                review_count_lakhs=float(row["Number of google review in lakhs"]),
                entrance_fee_inr=int(row["Entrance Fee in INR"]),
                hours_needed=float(row["time needed to visit in hrs"]),
                best_time=_clean_best_time(row["Best Time to visit"]),
                weekly_off=_clean_weekly_off(row["Weekly Off"]),
                dslr_allowed=str(row["DSLR Allowed"]).strip().lower() == "yes",
                airport_within_50km=str(row["Airport with 50km Radius"]).strip().lower() == "yes",
                established=str(row["Establishment Year"]).strip(),
                text=_document_text(row),
            )
        )
    return places
