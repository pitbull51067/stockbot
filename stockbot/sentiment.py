"""Lightweight, free, no-download sentiment (VADER + a few finance words)."""
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_an = SentimentIntensityAnalyzer()
_an.lexicon.update({
    "upgrade": 2.0, "upgrades": 2.0, "downgrade": -2.0, "downgrades": -2.0,
    "beats": 1.8, "beat": 1.5, "misses": -1.8, "miss": -1.5, "surge": 1.6, "surges": 1.6,
    "soar": 1.8, "soars": 1.8, "plunge": -2.0, "plunges": -2.0, "tumble": -1.8, "tumbles": -1.8,
    "slump": -1.6, "rally": 1.5, "lawsuit": -1.5, "probe": -1.2, "investigation": -1.3,
    "bankruptcy": -3.0, "fraud": -3.0, "recall": -1.5, "record": 1.0, "buyback": 1.2,
    "layoffs": -1.2, "guidance": 0.2, "outperform": 1.8, "underperform": -1.8,
})


def score(text):
    return float(_an.polarity_scores(text or "")["compound"])
