import requests


def post(webhook, text):
    """Send text to Discord, splitting only at line boundaries where possible."""
    if not webhook:
        print("\n[No DISCORD_WEBHOOK_URL set - printing instead]\n" + text)
        return False
    chunks, current = [], ""
    for line in text.splitlines():
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > 1900:
            if current:
                chunks.append(current)
                current = ""
            while len(line) > 1900:
                chunks.append(line[:1900])
                line = line[1900:]
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    for chunk in chunks:
        response = requests.post(webhook, json={"content": chunk}, timeout=20)
        response.raise_for_status()
    return True
