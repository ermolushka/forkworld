"""20 hand-made tasks, one injected bug each, for the smoke test."""

from forkworld.tasks import Task, inject


def _single(id: str, source: str, correct: str, broken: str, tests: str) -> Task:
    module = f"{id}.py"
    return inject(id, {module: source}, tests, (module, correct, broken))


TASKS: list[Task] = [
    _single(
        "total",
        """def total(numbers):
    result = 0
    for n in numbers:
        result += n
    return result
""",
        "result += n",
        "result = n",
        """from total import total

def test_sum():
    assert total([1, 2, 3]) == 6

def test_empty():
    assert total([]) == 0
""",
    ),
    _single(
        "even",
        """def evens(numbers):
    return [n for n in numbers if n % 2 == 0]
""",
        "n % 2 == 0",
        "n % 2 == 1",
        """from even import evens

def test_evens():
    assert evens([1, 2, 3, 4]) == [2, 4]
""",
    ),
    _single(
        "factorial",
        """def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
""",
        "range(2, n + 1)",
        "range(2, n)",
        """from factorial import factorial

def test_five():
    assert factorial(5) == 120

def test_zero():
    assert factorial(0) == 1
""",
    ),
    _single(
        "largest",
        """def largest(numbers):
    best = numbers[0]
    for n in numbers[1:]:
        if n > best:
            best = n
    return best
""",
        "if n > best:",
        "if n < best:",
        """from largest import largest

def test_positive():
    assert largest([3, 9, 2]) == 9

def test_negative():
    assert largest([-5, -2, -8]) == -2
""",
    ),
    _single(
        "average",
        """def average(numbers):
    if not numbers:
        return 0.0
    return sum(numbers) / len(numbers)
""",
        "sum(numbers) / len(numbers)",
        "sum(numbers) // len(numbers)",
        """from average import average

def test_fraction():
    assert average([1, 2]) == 1.5

def test_empty():
    assert average([]) == 0.0
""",
    ),
    _single(
        "vowels",
        """VOWELS = "aeiou"

def count_vowels(text):
    return sum(1 for ch in text.lower() if ch in VOWELS)
""",
        "text.lower()",
        "text",
        """from vowels import count_vowels

def test_lower():
    assert count_vowels("banana") == 3

def test_upper():
    assert count_vowels("AEIou") == 5
""",
    ),
    _single(
        "palindrome",
        """def is_palindrome(text):
    letters = [ch.lower() for ch in text if ch.isalnum()]
    return letters == letters[::-1]
""",
        "if ch.isalnum()",
        "if ch != ','",
        """from palindrome import is_palindrome

def test_sentence():
    assert is_palindrome("A man, a plan, a canal: Panama")

def test_not():
    assert not is_palindrome("hello")
""",
    ),
    _single(
        "clamp",
        """def clamp(value, low, high):
    return max(low, min(value, high))
""",
        "max(low, min(value, high))",
        "max(high, min(value, low))",
        """from clamp import clamp

def test_inside():
    assert clamp(5, 0, 10) == 5

def test_below():
    assert clamp(-1, 0, 10) == 0

def test_above():
    assert clamp(11, 0, 10) == 10
""",
    ),
    _single(
        "greet",
        """def greet(name, greeting="Hello"):
    return f"{greeting}, {name}!"
""",
        'greeting="Hello"',
        'greeting="Hi"',
        """from greet import greet

def test_default():
    assert greet("Ada") == "Hello, Ada!"

def test_custom():
    assert greet("Ada", "Yo") == "Yo, Ada!"
""",
    ),
    _single(
        "fizzbuzz",
        """def fizzbuzz(n):
    if n % 15 == 0:
        return "FizzBuzz"
    if n % 3 == 0:
        return "Fizz"
    if n % 5 == 0:
        return "Buzz"
    return str(n)
""",
        "n % 15 == 0",
        "n % 10 == 0",
        """from fizzbuzz import fizzbuzz

def test_both():
    assert fizzbuzz(15) == "FizzBuzz"

def test_single():
    assert [fizzbuzz(n) for n in (3, 5, 7, 10)] == ["Fizz", "Buzz", "7", "Buzz"]
""",
    ),
    _single(
        "unique",
        """def unique(items):
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
""",
        "            seen.add(item)\n",
        "",
        """from unique import unique

def test_order():
    assert unique([3, 1, 3, 2, 1]) == [3, 1, 2]
""",
    ),
    _single(
        "binary_search",
        """def binary_search(items, target):
    low, high = 0, len(items) - 1
    while low <= high:
        mid = (low + high) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
""",
        "while low <= high:",
        "while low < high:",
        """from binary_search import binary_search

def test_all_positions():
    items = [1, 3, 5, 7, 9]
    assert [binary_search(items, x) for x in items] == [0, 1, 2, 3, 4]

def test_missing():
    assert binary_search([1, 3, 5], 4) == -1
""",
    ),
    _single(
        "word_count",
        """def word_count(text):
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return counts
""",
        "counts.get(word, 0) + 1",
        "counts.get(word, 1) + 1",
        """from word_count import word_count

def test_counts():
    assert word_count("a b A") == {"a": 2, "b": 1}
""",
    ),
    _single(
        "discount",
        """def discounted(price, percent):
    if not 0 <= percent <= 100:
        raise ValueError("percent out of range")
    return price * (100 - percent) / 100
""",
        "price * (100 - percent) / 100",
        "price - percent",
        """import pytest
from discount import discounted

def test_discount():
    assert discounted(200, 10) == 180

def test_invalid():
    with pytest.raises(ValueError):
        discounted(10, 101)
""",
    ),
    _single(
        "stack",
        """class Stack:
    def __init__(self):
        self._items = []

    def push(self, item):
        self._items.append(item)

    def pop(self):
        return self._items.pop()

    def __len__(self):
        return len(self._items)
""",
        "return self._items.pop()",
        "return self._items.pop(0)",
        """from stack import Stack

def test_lifo():
    stack = Stack()
    stack.push(1)
    stack.push(2)
    assert stack.pop() == 2
    assert len(stack) == 1
""",
    ),
    _single(
        "flatten",
        """def flatten(items):
    result = []
    for item in items:
        if isinstance(item, list):
            result.extend(flatten(item))
        else:
            result.append(item)
    return result
""",
        "result.extend(flatten(item))",
        "result.extend(item)",
        """from flatten import flatten

def test_deep():
    assert flatten([1, [2, [3, [4]]], 5]) == [1, 2, 3, 4, 5]
""",
    ),
    _single(
        "chunks",
        """def chunks(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]
""",
        "range(0, len(items), size)",
        "range(0, len(items) - 1, size)",
        """from chunks import chunks

def test_remainder():
    assert chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
""",
    ),
    inject(
        "area",
        {
            "geometry.py": """def rectangle_area(width, height):
    return width * height
""",
            "area.py": """from geometry import rectangle_area

def square_area(side):
    return rectangle_area(side, side)
""",
        },
        """from area import square_area

def test_square():
    assert square_area(4) == 16
""",
        ("geometry.py", "width * height", "width + height"),
    ),
    inject(
        "report",
        {
            "formatting.py": """def money(amount):
    return f"${amount:.2f}"
""",
            "report.py": """from formatting import money

def line(name, amount):
    return f"{name}: {money(amount)}"
""",
        },
        """from report import line

def test_line():
    assert line("Tea", 3) == "Tea: $3.00"
""",
        ("report.py", "from formatting import money", "from formating import money"),
    ),
    inject(
        "convert",
        {
            "math_ops.py": """def subtract(a, b):
    return a - b
""",
            "convert.py": """from math_ops import subtract

def fahrenheit_to_celsius(f):
    return subtract(f, 32) * 5 / 9
""",
        },
        """from convert import fahrenheit_to_celsius

def test_freezing():
    assert fahrenheit_to_celsius(32) == 0

def test_boiling():
    assert fahrenheit_to_celsius(212) == 100
""",
        ("convert.py", "subtract(f, 32)", "subtract(32, f)"),
    ),
]
