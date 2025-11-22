# EVOLVE-BLOCK-START

def select_bin(existing_bins_snapshot, item_size_to_add):
    '''
    This function defines how the algorithm selects a bin for the incoming item.
    - Args:
        - `existing_bins_snapshot` (list): A read-only snapshot list of the currently allocated bins.
        - `item_size_to_add` (int): The size of the incoming item.
    - Return:
        - `selected_bin_id` (int): The id of the chosen bin. If you decide to allocate a new bin, return -1.
    '''
    sorted_bins = sorted(existing_bins_snapshot, key=lambda b: b.occupied_space)
    assert len(existing_bins_snapshot) > 0
    
    most_empty_bin = sorted_bins[0]
    selected_bin = None

    if len(sorted_bins) == 1:
        selected_bin = most_empty_bin
    else:
        second_empty_bin = sorted_bins[1]
        if second_empty_bin.remaining_space < item_size_to_add:
            selected_bin = most_empty_bin
        else:
            selected_bin = second_empty_bin
    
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
    pass

# EVOLVE-BLOCK-END