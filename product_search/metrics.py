
import math

# Relevance gains used in the ESCI dataset that we are `` using for evaluation. The gains are defined as follows:
# E: Exact (1.0)
# S: Substitutes (0.1)
# C: Complement(0.01)
# I: Irrelevant (0.0)
GAINS = {
    "E": 1.0,
    "S": 0.1,
    "C": 0.01,
    "I": 0.0
}


def dcg(labels, k=10):
    """ this allows us to calculate discounted cumulative gain."""
    score = 0.0

    for i, label in enumerate(labels[:k]):
        gain = GAINS[label]
        score += gain / math.log2(i + 2)

    return score
