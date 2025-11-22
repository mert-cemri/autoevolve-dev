"""
Example cascade evaluator for SysEvolve demonstrating multi-stage evaluation
"""

import time
import subprocess
import sys
import os
from sysevolve.evaluation_result import EvaluationResult


def evaluate(program_file):
    """
    Standard evaluation function (backward compatibility)
    
    Args:
        program_file: Path to the program file to evaluate
        
    Returns:
        Dictionary of metrics
    """
    # For backward compatibility, just run stage 1
    return evaluate_stage1(program_file)


def evaluate_stage1(program_file):
    """
    Stage 1: Basic functionality test - simple Fibonacci calculation
    
    Args:
        program_file: Path to the program file to evaluate
        
    Returns:
        EvaluationResult with metrics and artifacts
    """
    try:
        start_time = time.time()
        
        # Run the program with a simple test case
        result = subprocess.run([sys.executable, program_file], 
                              capture_output=True, text=True, timeout=5)
        
        execution_time = time.time() - start_time
        
        if result.returncode != 0:
            return EvaluationResult(
                metrics={
                    "stage1_passed": 0.0,
                    "combined_score": 0.0,
                    "execution_time": execution_time
                },
                artifacts={
                    "stage1_error": result.stderr,
                    "stage1_returncode": result.returncode
                }
            )
        
        # Parse the output to get the result
        output = result.stdout.strip()
        try:
            # Try to extract the Fibonacci result
            if "Fibonacci(10) = " in output:
                # Get the first occurrence
                lines = output.split('\n')
                for line in lines:
                    if "Fibonacci(10) = " in line:
                        result_value = int(line.split("Fibonacci(10) = ")[1])
                        break
                else:
                    result_value = 0
            else:
                result_value = int(output)
        except:
            result_value = 0
        
        # Calculate score based on correctness
        correct_answer = 55  # Fibonacci(10) = 55
        correctness = 1.0 if result_value == correct_answer else 0.0
        
        return EvaluationResult(
            metrics={
                "stage1_passed": correctness,
                "combined_score": correctness * 50,  # Lower weight for stage 1
                "correctness": correctness,
                "result_value": result_value,
                "execution_time": execution_time
            },
            artifacts={
                "stage1_output": output,
                "stage1_result_value": result_value
            }
        )
        
    except subprocess.TimeoutExpired:
        return EvaluationResult(
            metrics={
                "stage1_passed": 0.0,
                "combined_score": 0.0,
                "execution_time": 5.0
            },
            artifacts={
                "stage1_error": "Program timed out in stage 1",
                "stage1_timeout": True
            }
        )
    except Exception as e:
        return EvaluationResult(
            metrics={
                "stage1_passed": 0.0,
                "combined_score": 0.0,
                "execution_time": 0.0
            },
            artifacts={
                "stage1_error": str(e),
                "stage1_exception": True
            }
        )


def evaluate_stage2(program_file):
    """
    Stage 2: Performance test - larger Fibonacci calculation with timing
    
    Args:
        program_file: Path to the program file to evaluate
        
    Returns:
        EvaluationResult with metrics and artifacts
    """
    try:
        start_time = time.time()
        
        # Run the program with a larger test case
        result = subprocess.run([sys.executable, program_file], 
                              capture_output=True, text=True, timeout=10)
        
        execution_time = time.time() - start_time
        
        if result.returncode != 0:
            return EvaluationResult(
                metrics={
                    "stage2_passed": 0.0,
                    "combined_score": 0.0,
                    "execution_time": execution_time
                },
                artifacts={
                    "stage2_error": result.stderr,
                    "stage2_returncode": result.returncode
                }
            )
        
        # Parse the output
        output = result.stdout.strip()
        try:
            # Try to extract the Fibonacci result for a larger number
            if "Fibonacci(20) = " in output:
                lines = output.split('\n')
                for line in lines:
                    if "Fibonacci(20) = " in line:
                        result_value = int(line.split("Fibonacci(20) = ")[1])
                        break
                else:
                    result_value = 0
            elif "Fibonacci(10) = " in output:
                lines = output.split('\n')
                for line in lines:
                    if "Fibonacci(10) = " in line:
                        result_value = int(line.split("Fibonacci(10) = ")[1])
                        break
                else:
                    result_value = 0
            else:
                result_value = int(output)
        except:
            result_value = 0
        
        # Calculate score based on correctness and performance
        correct_answer = 6765  # Fibonacci(20) = 6765, or 55 for Fibonacci(10)
        if "Fibonacci(20)" in output:
            expected = 6765
        else:
            expected = 55
            
        correctness = 1.0 if result_value == expected else 0.0
        
        # Performance bonus (faster is better)
        performance_bonus = max(0, 1.0 - execution_time / 5.0)  # Bonus for execution under 5 seconds
        
        return EvaluationResult(
            metrics={
                "stage2_passed": correctness,
                "combined_score": correctness * 30 + performance_bonus * 20,  # Medium weight for stage 2
                "correctness": correctness,
                "performance_bonus": performance_bonus,
                "result_value": result_value,
                "execution_time": execution_time
            },
            artifacts={
                "stage2_output": output,
                "stage2_result_value": result_value,
                "stage2_performance": f"{execution_time:.3f}s"
            }
        )
        
    except subprocess.TimeoutExpired:
        return EvaluationResult(
            metrics={
                "stage2_passed": 0.0,
                "combined_score": 0.0,
                "execution_time": 10.0
            },
            artifacts={
                "stage2_error": "Program timed out in stage 2",
                "stage2_timeout": True
            }
        )
    except Exception as e:
        return EvaluationResult(
            metrics={
                "stage2_passed": 0.0,
                "combined_score": 0.0,
                "execution_time": 0.0
            },
            artifacts={
                "stage2_error": str(e),
                "stage2_exception": True
            }
        )


