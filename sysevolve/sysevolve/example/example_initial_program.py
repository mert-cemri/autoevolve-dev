"""
Simple example initial program for SysEvolve
"""

def fibonacci(n):
    """Calculate the nth Fibonacci number"""
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

def main():
    """Main function"""
    result = fibonacci(10)
    print(f"Fibonacci(10) = {result}")
    return result

if __name__ == "__main__":
    main()
