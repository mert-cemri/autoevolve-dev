# EVOLVE-BLOCK-START

import numpy as np

M_BID_CAT = dict()
B2_ITEM_NUM = 0
M = 8
CUR_BIN_CAT = None

def _get_item_cat(item_size_to_add, bin_cap):
    item_size_to_cap = float(np.clip(item_size_to_add / bin_cap, 0, 1))
    assert 0 <= item_size_to_cap <= 1
    item_cat = None
    if item_size_to_cap > 0.5:
        assert 0.5 < item_size_to_cap <= 1
        item_cat = "A"
    elif item_size_to_cap > 0.4:
        assert 0.4 < item_size_to_cap <= 0.5
        item_cat = "B1"
    elif item_size_to_cap > (1/3):
        assert (1/3) < item_size_to_cap <= 0.4
        item_cat = "B2"
    else:
        assert 0 <= item_size_to_cap <= (1/3)
        item_cat = "X"
    assert item_cat in ["A", "B1", "B2", "X"]
    return item_cat

def _get_bin_cat(item_cat):
    bin_cat = None
    if item_cat == "A":
        bin_cat = 1
    elif item_cat == "B1":
        bin_cat = 2
    elif item_cat == "B2":
        if (B2_ITEM_NUM % M) != 0:
            bin_cat = 3
        else:
            assert B2_ITEM_NUM % M == 0
            bin_cat = 1
    else:
        assert item_cat == "X"
        bin_cat = 4
    assert bin_cat in [1, 2, 3, 4]
    return bin_cat

def select_bin(existing_bins_snapshot, item_size_to_add):
    '''
    This function defines how the algorithm selects a bin for the incoming item.
    - Args:
        - `existing_bins_snapshot` (list): A read-only snapshot list of the currently allocated bins.
        - `item_size_to_add` (int): The size of the incoming item.
    - Return:
        - `selected_bin_id` (int): The id of the chosen bin. If you decide to allocate a new bin, return -1.
    '''
    global B2_ITEM_NUM
    global CUR_BIN_CAT
    assert len(existing_bins_snapshot) > 0
    bin_cap = existing_bins_snapshot[0].capacity
    item_cat = _get_item_cat(item_size_to_add, bin_cap)
    if item_cat == "B2":
        B2_ITEM_NUM += 1
    
    bin_cat = _get_bin_cat(item_cat)
    CUR_BIN_CAT = bin_cat

    candidate_bin_list =[b for b in existing_bins_snapshot if M_BID_CAT[b.id] == bin_cat and b.remaining_space >= item_size_to_add]
    selected_bin = None
    if len(candidate_bin_list) > 0:
        selected_bin = min(candidate_bin_list, key=lambda b: b.id)
        assert selected_bin.remaining_space >= item_size_to_add
    
    if selected_bin == None:
        return -1
    
    return selected_bin.id


def update_after_select(existing_bins_snapshot, item_size_added, bin_id_selected):
    '''
    This function defines how the algorithm updates the metadata it maintains immediately after the item is added.
    - Args:
        - `existing_bins_snapshot` (list): A read-only snapshot list of the currently allocated bins.
        - `item_size_added` (int): The size of the item just added.
        - `selected_bin_id` (int): The id of the bin that received the item.
    - Return: `None`
    '''
    global CUR_BIN_CAT
    global B2_ITEM_NUM
    assert len(existing_bins_snapshot) > 0
    bin_cap = existing_bins_snapshot[0].capacity
    if CUR_BIN_CAT == None:
        assert len(existing_bins_snapshot) == 1 or all([b.remaining_space < item_size_added for b in existing_bins_snapshot[:-1]])
        item_cat = _get_item_cat(item_size_added, bin_cap)
        if item_cat == "B2":
            B2_ITEM_NUM += 1
        bin_cat = _get_bin_cat(item_cat)
        CUR_BIN_CAT = bin_cat

    
    if bin_id_selected == -1:
        new_bin = existing_bins_snapshot[-1]
        assert new_bin.occupied_space == item_size_added
        M_BID_CAT[new_bin.id] = CUR_BIN_CAT

    CUR_BIN_CAT = None

# EVOLVE-BLOCK-END