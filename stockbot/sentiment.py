"""Small headline tone score. VADER is preferred; a small fallback keeps tests/offline runs usable."""
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _analyzer = SentimentIntensityAnalyzer()
    _analyzer.lexicon.update({
        "upgrade": 2.0, "upgrades": 2.0, "downgrade": -2.0, "downgrades": -2.0,
        "beats": 1.8, "beat": 1.5, "misses": -1.8, "miss": -1.5, "surge": 1.6, "surges": 1.6,
        "soar": 1.8, "soars": 1.8, "plunge": -2.0, "plunges": -2.0, "tumble": -1.8, "tumbles": -1.8,
        "slump": -1.6, "rally": 1.5, "lawsuit": -1.5, "probe": -1.2, "investigation": -1.3,
        "bankruptcy": -3.0, "fraud": -3.0, "recall": -1.5, "record": 1.0, "buyback": 1.2,
        "layoffs": -1.2, "guidance": 0.2, "outperform": 1.8, "underperform": -1.8,
    })
except ImportError:
    _analyzer = None
    _positive = {"beat", "beats", "upgrade", "upgrades", "surge", "surges", "soar", "soars", "rally", "outperform", "buyback"}
    _negative = {"miss", "misses", "downgrade", "downgrades", "plunge", "plunges", "lawsuit", "probe", "investigation", "bankruptcy", "fraud", "recall", "layoffs", "underperform"}


def score(text):
    text = text or ""
    if _analyzer is not None:
        return float(_analyzer.polarity_scores(text)["compound"])
    words = {word.strip(".,:;!?()[]{}\"'").lower() for word in text.split()}
    positives = len(words & _positive)
    negatives = len(words & _negative)
    if positives + negatives == 0:
        return 0.0
    return float((positives - negatives) / (positives + negatives))
