def select_bin(existing_bins_snapshot, item_size_to_add):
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
    pass