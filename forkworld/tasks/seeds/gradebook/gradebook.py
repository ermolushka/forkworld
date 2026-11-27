from grading import letter, weighted


class Gradebook:
    def __init__(self):
        self.students = {}

    def add(self, name, kind, score):
        if kind not in ("homework", "exam"):
            raise ValueError("unknown kind")
        if not 0 <= score <= 100:
            raise ValueError("score out of range")
        record = self.students.setdefault(name, {"homework": [], "exam": []})
        record[kind].append(score)

    def final(self, name):
        record = self.students[name]
        return round(weighted(record["homework"], record["exam"]), 1)

    def report(self):
        return {name: letter(self.final(name)) for name in self.students}

    def ranking(self):
        return sorted(self.students, key=lambda name: (-self.final(name), name))
