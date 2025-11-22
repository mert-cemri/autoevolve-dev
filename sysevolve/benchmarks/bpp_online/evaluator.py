import os
import time
import numpy as np
import tempfile
import subprocess
import pickle
import json

def _log_metrics(code: str, metrics: dict):
    dst_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openevolve_metrics.jsonl")
    log_entry = {
        "code": code,
        "metrics": metrics
    }
    with open(dst_path, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

def run_with_timeout(stage_id, timeout_seconds=20):
    # Create a tempfile to store bpp_simuate result
    with tempfile.NamedTemporaryFile(dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp"), suffix=".pickle", delete=False) as temp_file:
        result_path = temp_file.name
    
    try:
        process = subprocess.Popen(
            ['python', os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpp_simulate.py"), "--stage_id", str(stage_id), "--result_path", result_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        try:
            start = time.time()
            stdout, stderr = process.communicate(timeout=timeout_seconds)
            end = time.time()
            exit_code = process.returncode
            # Always print output for debugging purposes
            print(f"Subprocess stdout: {stdout.decode()}")
            if stderr:
                print(f"Subprocess stderr: {stderr.decode()}")
            # Still raise an error for non-zero exit codes, but only after printing the output
            if exit_code != 0:
                raise RuntimeError(f"Process exited with code {exit_code}")
            # Load the results
            if os.path.exists(result_path):
                with open(result_path, "rb") as f:
                    results = pickle.load(f)

                # Check if an error was returned
                if "error" in results:
                    raise RuntimeError(f"Program execution failed: {results['error']}")

                assert f"run_time_stage{stage_id}" not in results, f"Miss run_time in results"
                results[f"run_time_stage{stage_id}"] = round(end - start, 4)
                return results
            else:
                raise RuntimeError("Results file not found")
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"Process timed out after {timeout_seconds} seconds")
    finally:
        # Ensure process is killed if still running
        if process and process.poll() is None:
            print("Killing subprocess...")
            process.kill()
            process.wait()
        if os.path.exists(result_path):
            os.remove(result_path)
    
def evaluate(program_path: str):
    try: 
        code_str = open(program_path, 'r', encoding="utf-8").read()
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "My.py"), 'w') as f:
            f.write(code_str)
        trace_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace", "train")
        try:
            result_dict = run_with_timeout(stage_id=2, timeout_seconds=80) #TIMEOUT for stage2 (init: ~40s)
            assert all([f in result_dict for f in os.listdir(trace_folder)]), "Miss some workload results."
            assert len(result_dict) == len(os.listdir(trace_folder)) + 1, "Miss some workload result(s)."
            result_list = [result_dict[f] for f in os.listdir(trace_folder)]
            assert all(isinstance(r, float) for r in result_list), "Invalid result type(s) for some workload(s)."
            combined_score = round(
                float(np.mean(result_list)),
                6
            )
            assert "combined_score" not in result_dict, "combined_score error"
            result_dict["combined_score"] = combined_score
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "My.py"), 'w') as f:
                f.write("")
            _log_metrics(code_str, result_dict)
            return {
                "runs_successfully": 1.0,
                "combined_score": combined_score,
            }
        except TimeoutError:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "My.py"), 'w') as f:
                f.write("")
            return {
                "runs_successfully": 0.0,
                'combined_score': 0.0,
                'error': f"Error - Timeout"
            }
        except Exception as e:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "My.py"), 'w') as f:
                f.write("")
            return {
                "runs_successfully": 0.0,
                'combined_score': 0.0,
                'error': f"Error - {str(e)}"
            }
            
    except Exception as e:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "My.py"), 'w') as f:
            f.write("")
        return {
            "runs_successfully": 0.0,
            'combined_score': 0.0,
            'error': f"Error - {str(e)}"
        }
    
# if __name__ == "__main__":
#     for program in [
#         "almost_worst_fit",
#         "best_fit",
#         "first_fit",
#         "harmonic_k",
#         "next_fit",
#         "refined_first_fit",
#         "worst_fit"
#     ]:
#         program_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "init_programs", f"{program}.py")
#         start_time = time.time()
#         with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "My.py"), 'w') as f:
#             f.write(open(program_path, 'r').read())
#         result_dict = evaluate_stage2(program_path)
#         end_time = time.time()
#         print(f"Program: {program}, Result: {result_dict}, Time taken: {end_time - start_time} seconds")