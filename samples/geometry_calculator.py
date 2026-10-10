"""
NODUS Test Sample: geometry_calculator.py
Negative Control Sample:
Clean, concise Python module with zero architectural smells or anti-patterns.
"""

class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def distance_to(self, other: "Point") -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        return (dx ** 2 + dy ** 2) ** 0.5
