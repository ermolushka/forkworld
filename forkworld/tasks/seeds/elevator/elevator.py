from requests_queue import RequestQueue
from settings import SECONDS_PER_FLOOR, SECONDS_PER_STOP


class Elevator:
    def __init__(self, floor=0):
        self.floor = floor
        self.direction = 1
        self.queue = RequestQueue()
        self.elapsed = 0

    def call(self, floor):
        self.queue.add(floor)

    def move_to(self, floor):
        distance = abs(floor - self.floor)
        if floor != self.floor:
            self.direction = 1 if floor > self.floor else -1
        self.elapsed += distance * SECONDS_PER_FLOOR + SECONDS_PER_STOP
        self.floor = floor

    def run(self):
        visited = []
        for floor in self.queue.ordered(self.floor, self.direction):
            self.move_to(floor)
            visited.append(floor)
        self.queue.floors.clear()
        return visited
