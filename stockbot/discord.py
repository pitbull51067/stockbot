import requests


def post(webhook, text):
    """Send text to Discord (auto-splits to fit the 2000-character limit)."""
    if not webhook:
        print("\n[No DISCORD_WEBHOOK_URL set - printing instead]\n" + text)
        return False
    chunks, cur = [], ""
    for para in text.split("\n\n"):
        if len(cur) + len(para) + 2 > 1900:
            if cur:
                chunks.append(cur)
            cur = para[:1900]
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        chunks.append(cur)
    for c in chunks:
        r = requests.post(webhook, json={"content": c}, timeout=20)
        r.raise_for_status()
    return True
