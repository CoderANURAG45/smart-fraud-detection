import re

SUSPICIOUS_KEYWORDS = [
    "urgent",
    "immediately",
    "bank transfer",
    "verify your account",
    "click here",
    "password",
    "confidential",
    "limited time",
]

def keyword_flag(text: str):
    text_lower = text.lower()
    flags = []

    for word in SUSPICIOUS_KEYWORDS:
        if word in text_lower:
            flags.append(f"Suspicious keyword detected: '{word}'")

    return flags


def url_flag(text: str):
    urls = re.findall(r'(https?://\S+)', text)
    if urls:
        return [f"URL detected: {url}" for url in urls]
    return []


def amount_flag(text: str):
    amounts = re.findall(r'\b\d{4,}\b', text)
    if amounts:
        return [f"Large numeric value detected: {amt}" for amt in amounts]
    return []


def run_all_rules(text: str):
    flags = []
    flags.extend(keyword_flag(text))
    flags.extend(url_flag(text))
    flags.extend(amount_flag(text))

    return flags
