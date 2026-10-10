"""
NODUS Test Sample: data_processor.py
Demonstrates architectural code smells:
1. Long Parameter List (11 parameters)
2. High Cyclomatic Complexity / Deeply Nested Conditionals (4 levels of nested if-statements)
3. Dead Parameters / Unused Flags (flag1, flag2, flag3, opt1, opt2, opt3, max_iter, debug)
"""

def process_data(data, flag1, flag2, flag3, mode, opt1, opt2, opt3, thresh, max_iter, debug):
    results = []
    for item in data:
        if flag1:
            if flag2:
                if flag3:
                    if mode == 1:
                        results.append(item * 2)
                    elif mode == 2:
                        results.append(item + 10)
    return results


if __name__ == "__main__":
    test_data = [1, 2, 3, 4, 5]
    print("Testing original process_data:")
    out = process_data(test_data, True, True, True, 1, None, None, None, 0.5, 100, False)
    print("Result:", out)
