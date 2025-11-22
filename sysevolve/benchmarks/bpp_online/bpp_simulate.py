import os
import numpy as np
import pickle
import My
import importlib
from typing import Tuple, List, Dict
import time
import argparse
import traceback


class Bin:
    def __init__(self, id, cap, size):
        if (not isinstance(id, int)) or id < 0:
            raise ValueError(f"ID must be a non-negative integer: {id}")
        
        true_cap = None
        try:
            true_cap = int(cap)
        except Exception:
            pass
        if (true_cap == None) or true_cap < 0:
            raise ValueError(f"CAP must be non-negative integer: {true_cap}")
        

        true_size = None
        try:
            true_size = int(size)
        except Exception:
            pass
        if (true_size == None) or (true_size < 0) or (true_size > cap):
            raise ValueError(f"SIZE must be non-negative integer and not exceed CAP: {true_size} (cap={true_cap}).")
        
        self.__id = id
        self.__cap = true_cap
        self.__size = true_size

    @property
    def occupied_space(self):
        return self.__size
    
    @property
    def id(self):
        return self.__id
    
    @property
    def capacity(self):
        return self.__cap
    
    @property
    def remaining_space(self):
        r_space = self.__cap - self.__size
        assert r_space >= 0
        return r_space
    
class BPPEvalConfig:
    def __init__(self, trace_path):
        if not os.path.exists(trace_path):
            raise ValueError("TRACE_PATH must be an existing path.")
        self.trace_path = trace_path
        instances = pickle.load(open(trace_path, "rb"))
        self.instance = None
        self.l1_bound = None
        assert len(instances) == 2
        for name in instances:
            if name == "l1_bound":
                self.l1_bound = float(instances["l1_bound"])
                continue
            self.instance = instances[name]
        assert self.instance != None
        assert self.l1_bound != None
        
    
    def to_dict(self):
        return {
            "trace_path": self.trace_path,
            "l1_bound": self.l1_bound
        }

class BPPEval:
    def __init__(self, config: BPPEvalConfig):
        self.__item_list = config.instance["items"]
        self.__l1_bound = config.l1_bound
        assert len(self.__item_list) == config.instance["num_items"]
        self.__bins: List[Bin] = []
        self.__bin_cap = config.instance["capacity"]
        importlib.reload(My)
        self.select_bin_func = My.select_bin
        self.update_after_select_func = My.update_after_select

    @property
    def existing_bins_snapshot(self):
        return self.__bins
    
    def admit(self, item):
        if item == 0:
            return False
        if item > self.__bin_cap:
            return False
        return True
    
    def simulate(self):
        for item in self.__item_list:
            if self.admit(item) == False:
                continue

            if all([b.remaining_space < item for b in self.__bins]):
                selected_bin_id = -1
            else:
                selected_bin_id = self.select_bin_func(self.existing_bins_snapshot, item)

            if selected_bin_id == -1:
                new_bin = Bin(id=len(self.__bins), cap=self.__bin_cap, size=item)
                self.__bins.append(new_bin)
                assert [b.id for b in self.__bins] == list(range(len(self.__bins)))
            else:
                assert 0 <= selected_bin_id < len(self.__bins)
                selected_bin: Bin = self.__bins[selected_bin_id]
                assert selected_bin.remaining_space >= item
                new_bin = Bin(
                    id=selected_bin_id,
                    cap=self.__bin_cap,
                    size=item + selected_bin.occupied_space
                )
                assert new_bin.id == selected_bin.id == selected_bin_id
                self.__bins[selected_bin_id] = new_bin
                assert new_bin.occupied_space - selected_bin.occupied_space == item

            self.update_after_select_func(self.existing_bins_snapshot, item, selected_bin_id)
        
        assert all([b.occupied_space > 0 for b in self.__bins])
        assert sum([b.occupied_space for b in self.__bins]) == sum(self.__item_list)
        assert len(self.__bins) >= self.__l1_bound


        # return (len(self.__bins) - self.__l1_bound) / self.__l1_bound ## Bin usage w.r.t lower bound, lower is better
        upper_bound = len(self.__item_list)  # Worst case: each item in its own bin

        return round((upper_bound - len(self.__bins)) / (upper_bound - self.__l1_bound), 8)  # higher is better

def simulate_bpp(stage_id):
    result_dict = dict()
    trace_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace")
    if stage_id == 1:
        trace_path_list = [
            os.path.join(trace_folder, "rand_500_100_0.1_0.7_0.pickle"),
        ]
    else:
        assert stage_id == 2, f"Invalid STAGE_ID: {stage_id}, must be 1 or 2."
        trace_folder = os.path.join(trace_folder, "train")
        trace_path_list = [os.path.join(trace_folder, f) for f in sorted(os.listdir(trace_folder))]
    
    for trace_path in trace_path_list:
        config = BPPEvalConfig(trace_path)
        evaluator = BPPEval(config)
        score = evaluator.simulate()
        result_dict[os.path.basename(trace_path)] = score
    
    return result_dict

parser = argparse.ArgumentParser()
parser.add_argument('--stage_id', type=int, required=True, choices=[1, 2], help='Stage ID: 1 or 2')
parser.add_argument('--result_path', type=str, required=True, help='Path to save the evaluation results')

args = parser.parse_args()
stage_id = args.stage_id
result_path = args.result_path

try:
    result_dict = simulate_bpp(stage_id)
    assert 'error' not in result_dict
    with open(result_path, 'wb') as f:
        pickle.dump(result_dict, f)
    print(f"Results saved to {result_path}")
except Exception as e:
    print(f"Error in subprocess: {str(e)}")
    traceback.print_exc()
    with open(result_path, 'wb') as f:
        pickle.dump({'error': str(e)}, f)
    print(f"Error saved to {result_path}")