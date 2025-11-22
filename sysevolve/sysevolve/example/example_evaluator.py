"""
Simple example evaluator for SysEvolve
"""

import time
import subprocess
import sys
import os


def evaluate(program_file):
    """
    Evaluate a program and return metrics
    
    Args:
        program_file: Path to the program file to evaluate
        
    Returns:
        Dictionary of metrics
    """
    try:
        # Run the program and measure execution time
        start_time = time.time()
        
        # Execute the program
        result = subprocess.run([sys.executable, program_file], 
                              capture_output=True, text=True, timeout=10)
        
        execution_time = time.time() - start_time
        
        if result.returncode != 0:
            return {
                "combined_score": 0.0,
                "error": result.stderr,
                "execution_time": execution_time
            }
        
        # Parse the output to get the result
        output = result.stdout.strip()
        try:
            # Try to extract the Fibonacci result
            if "Fibonacci(10) = " in output:
                result_value = int(output.split("Fibonacci(10) = ")[1])
            else:
                result_value = int(output)
        except:
            result_value = 0
        
        # Calculate score based on correctness and speed
        # Correct answer for Fibonacci(10) is 55
        correct_answer = 55
        correctness = 1.0 if result_value == correct_answer else 0.0
        
        # Speed bonus (faster is better, but correctness is more important)
        speed_bonus = max(0, 1.0 - execution_time / 10.0)  # Bonus for execution under 10 seconds
        
        # Combined score (correctness is weighted heavily)
        combined_score = correctness * 100 + speed_bonus * 10
        
        return {
            "combined_score": combined_score,
            "correctness": correctness,
            "speed_bonus": speed_bonus,
            "result_value": result_value,
            "execution_time": execution_time,
            "output": output
        }
        
    except subprocess.TimeoutExpired:
        return {
            "combined_score": 0.0,
            "error": "Program timed out",
            "execution_time": 10.0
        }
    except Exception as e:
        return {
            "combined_score": 0.0,
            "error": str(e),
            "execution_time": 0.0
        }
