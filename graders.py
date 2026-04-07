def normalize(text):
    return text.strip().lower()

def grade_classification(preds, truths):
    score = 0
    for p, t in zip(preds, truths):
        if normalize(p) == normalize(t):
            score += 1
    return score / len(truths)


def grade_prioritization(preds, truths):
    score = 0
    for p, t in zip(preds, truths):
        if normalize(p) == normalize(t):
            score += 1
        elif t == "important" and p in ["high", "urgent"]:
            score += 0.7  # partial credit
    return score / len(truths)


def grade_reply(response, expected):
    response = normalize(response)
    expected = normalize(expected)

    if expected in response:
        return 1.0
    elif any(word in response for word in expected.split()):
        return 0.5
    return 0.0