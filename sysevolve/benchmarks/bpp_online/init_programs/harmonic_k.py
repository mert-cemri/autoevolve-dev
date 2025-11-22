# EVOLVE-BLOCK-START

import numpy as np

K = 4
M_BID_CAT = dict()
CUR_BIN_CAT = None

def _get_item_cat(item_size, bin_cap):
    item_size_to_cap = float(np.clip(item_size / bin_cap, 0, 1))
    assert 0 <= item_size_to_cap <= 1
    
    item_cat = None
    if item_size_to_cap == 0:
        item_cat = K
    else:
        item_cat = min(int(1 / item_size_to_cap), K)
    
    assert item_cat in list(range(1, K+1))
    return item_cat


def select_bin(existing_bins_snapshot, item_size_to_add):
    '''
    This function defines how the algorithm selects a bin for the incoming item.
    - Args:
        - `existing_bins_snapshot` (list): A read-only snapshot list of the currently allocated bins.
        - `item_size_to_add` (int): The size of the incoming item.
    - Return:
        - `selected_bin_id` (int): The id of the chosen bin. If you decide to allocate a new bin, return -1.
    '''
    global CUR_BIN_CAT
    assert len(existing_bins_snapshot) > 0
    bin_cap = existing_bins_snapshot[0].capacity
    item_cat = _get_item_cat(item_size_to_add, bin_cap)
    
    CUR_BIN_CAT = item_cat

    selected_bin = None
    if item_cat == K:
        # next-fit
        candidate_bin_list = [b for b in existing_bins_snapshot if M_BID_CAT[b.id] == item_cat]
        if len(candidate_bin_list) > 0:
            last_bin = max(candidate_bin_list, key=lambda b: b.id)
            if last_bin.remaining_space >= item_size_to_add:
                selected_bin = last_bin
    else:
        # first-fit
        assert item_cat in list(range(1, K))
        candidate_bin_list =[b for b in existing_bins_snapshot if M_BID_CAT[b.id] == item_cat and b.remaining_space >= item_size_to_add]
        if len(candidate_bin_list) > 0:
            selected_bin = min(candidate_bin_list, key=lambda b: b.id)
        
    
    if selected_bin == None:
        return -1
    

    assert selected_bin.remaining_space >= item_size_to_add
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
    assert len(existing_bins_snapshot) > 0
    bin_cap = existing_bins_snapshot[0].capacity
    if CUR_BIN_CAT == None:
        assert len(existing_bins_snapshot) == 1 or all([b.remaining_space < item_size_added for b in existing_bins_snapshot[:-1]])
        item_cat = _get_item_cat(item_size_added, bin_cap)
        CUR_BIN_CAT = item_cat

    
    if bin_id_selected == -1:
        new_bin = existing_bins_snapshot[-1]
        assert new_bin.occupied_space == item_size_added
        M_BID_CAT[new_bin.id] = CUR_BIN_CAT

    CUR_BIN_CAT = None

# EVOLVE-BLOCK-END