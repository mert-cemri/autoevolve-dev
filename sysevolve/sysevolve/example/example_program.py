"""
Example program for testing cascade evaluation
"""

def fibonacci(n):
    """Calculate the nth Fibonacci number"""
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

def main():
    """Main function that demonstrates Fibonacci calculations"""
    # Stage 1: Basic test
    print(f"Fibonacci(10) = {fibonacci(10)}")
    
    # Stage 2: Performance test
    print(f"Fibonacci(20) = {fibonacci(20)}")
    
    # Stage 3: Multiple test cases
    test_cases = [0, 1, 5, 10, 15]
    for n in test_cases:
        print(f"Fibonacci({n}) = {fibonacci(n)}")

if __name__ == "__main__":
    main()
