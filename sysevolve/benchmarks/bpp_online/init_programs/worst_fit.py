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
    max_remaining_bin_id = None
    max_remaining_space = -1
    for b in existing_bins_snapshot:
        if (b.remaining_space >= item_size_to_add) and (b.remaining_space > max_remaining_space):
            max_remaining_bin_id = b.id
            max_remaining_space = b.remaining_space
    assert max_remaining_bin_id != None
    assert max_remaining_space >= item_size_to_add
    return max_remaining_bin_id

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