from durations import parse, render


class Playlist:
    def __init__(self, name):
        self.name = name
        self.tracks = []
        self.position = 0

    def add(self, title, length):
        self.tracks.append((title, parse(length)))

    def titles(self):
        return [title for title, _ in self.tracks]

    def total(self):
        return render(sum(seconds for _, seconds in self.tracks))

    def current(self):
        if not self.tracks:
            return None
        return self.tracks[self.position][0]

    def skip(self, steps=1):
        if self.tracks:
            self.position = (self.position + steps) % len(self.tracks)
        return self.current()

    def move(self, title, index):
        old = self.titles().index(title)
        track = self.tracks.pop(old)
        self.tracks.insert(index, track)

    def fits(self, limit):
        """Titles that fit, in order, within `limit` seconds."""
        chosen = []
        used = 0
        for title, seconds in self.tracks:
            if used + seconds > limit:
                continue
            chosen.append(title)
            used += seconds
        return chosen
