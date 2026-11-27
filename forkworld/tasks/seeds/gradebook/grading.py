from settings import CUTOFFS, DROPPED_SCORES, EXAM_WEIGHT, HOMEWORK_WEIGHT


def mean(scores):
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def drop_lowest(scores, count=DROPPED_SCORES):
    if len(scores) <= count:
        return list(scores)
    return sorted(scores)[count:]


def weighted(homework, exams):
    return mean(drop_lowest(homework)) * HOMEWORK_WEIGHT + mean(exams) * EXAM_WEIGHT


def letter(score):
    for grade, cutoff in CUTOFFS.items():
        if score >= cutoff:
            return grade
    return "F"
