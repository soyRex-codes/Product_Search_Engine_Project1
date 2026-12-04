# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume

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


"""very similar to dcg, but we normalize the score by the ideal dcg to get a value between 0 and 1. 
        it is very important metric because it allows us to compare the performance of different ranking algorithms on the same dataset. 
        it is going to be very crucial for us to evaluate the performance of our ranking algorithms and to make sure that we are making
        progress towards our goal of improving the relevance of our search results."""
        
def ndcg(labels, k=10):
    """this function calculates normalized discounted cumulative gain."""

    # Calculate the score of the returned ranking
    actual_dcg = dcg(labels, k)

    # Sort labels by relevance to get the ideal ranking
    ideal_labels = sorted(
        labels,
        key=lambda label: GAINS[label],
        reverse=True
    )

    ideal_dcg = dcg(ideal_labels, k)

    # Avoid division by zero
    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg

# we can also calculate precision at k, which is the fraction of relevant items in the top k results. 
# this is very important metric because it allows us to evaluate the performance of our ranking algorithms 
# and to make sure that we are making progress towards our goal of improving the relevance of our search results.

def precision_at_k(labels, k=5):
    """Calculate the fraction of exact matches in the top k results."""

    if k <= 0:
        return 0.0

    exact_matches = labels[:k].count("E")

    return exact_matches / k

# Recall at k is a metric that measures the fraction of relevant items that are retrieved in the top k results.
def recall_at_k(labels, k=10):
    """ this will help us calculate the fraction of exact matches retrieved in the top k."""

    total_exact = labels.count("E")

    # Avoid division by zero
    if total_exact == 0:
        return 0.0

    if k <= 0:
        return 0.0

    retrieved_exact = labels[:k].count("E")

    return retrieved_exact / total_exact
