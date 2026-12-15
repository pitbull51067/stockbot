"""Reddit chatter (free API, optional). Counts how often each shortlisted ticker is
mentioned in popular finance subreddits and how positive the titles are."""
import re

from . import sentiment

STOP = {"A", "I", "IT", "ALL", "ARE", "ON", "FOR", "NOW", "CAN", "ONE", "HAS", "NEW", "BIG", "OUT",
        "GO", "SO", "AN", "BE", "BY", "AT", "ANY", "WELL", "LOVE", "TRUE", "REAL", "FAST", "OPEN"}
TOKEN = re.compile(r"\$?[A-Za-z]{1,5}")


def collect(tickers, cfg):
    s = cfg["secrets"]
    if not (s.get("REDDIT_CLIENT_ID") and s.get("REDDIT_CLIENT_SECRET")):
        print("  Reddit keys not set; skipping social data")
        return {}
    try:
        import praw
    except ImportError:
        return {}
    wanted = set(tickers)
    stats = {t: {"n": 0, "sum": 0.0} for t in wanted}
    try:
        reddit = praw.Reddit(client_id=s["REDDIT_CLIENT_ID"], client_secret=s["REDDIT_CLIENT_SECRET"],
                             user_agent="stockbot/1.0 personal research", check_for_async=False)
        limit = cfg["social"]["posts_per_feed"]
        for sub in cfg["social"]["subreddits"]:
            for feed in (reddit.subreddit(sub).hot(limit=limit), reddit.subreddit(sub).new(limit=limit)):
                for post in feed:
                    title = post.title or ""
                    sc = None
                    for tok in set(TOKEN.findall(title)):
                        cash = tok.startswith("$")
                        sym = tok.lstrip("$").upper()
                        if sym not in wanted or sym in STOP:
                            continue
                        if not cash and (len(sym) < 3 or not tok.isupper()):
                            continue
                        sc = sentiment.score(title) if sc is None else sc
                        stats[sym]["n"] += 1
                        stats[sym]["sum"] += sc
    except Exception as e:
        print(f"  Reddit fetch failed: {e}")
        return {}
    return {t: {"mentions": v["n"], "sentiment": (v["sum"] / v["n"]) if v["n"] else None}
            for t, v in stats.items() if v["n"] > 0}
