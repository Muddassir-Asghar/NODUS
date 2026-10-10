"""
NODUS Test Sample: matrix_aggregator.py
Demonstrates architectural code smell:
1. Multiply Nested Container Comprehension (3 levels of nested list comprehensions with inline conditionals)
"""

def aggregate_matrices(tensor_batch, mask_threshold):
    # Multiply Nested Container Comprehension Anti-Pattern
    return [
        [
            [val * 2 for val in row if val > mask_threshold]
            for row in matrix
            if any(cell > mask_threshold for cell in row)
        ]
        for matrix in tensor_batch
    ]
