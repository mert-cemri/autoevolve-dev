def select_bin(existing_bins_snapshot, item_size_to_add):
    min_remaining_bin_id = None
    min_remaining_space = None
    for b in existing_bins_snapshot:
        if min_remaining_space == None:
            min_remaining_space = b.capacity + 1
        if (b.remaining_space >= item_size_to_add) and (b.remaining_space < min_remaining_space):
            min_remaining_bin_id = b.id
            min_remaining_space = b.remaining_space
    assert min_remaining_bin_id != None
    assert min_remaining_space >= item_size_to_add
    return min_remaining_bin_id

def update_after_select(existing_bins_snapshot, item_size_added, bin_id_selected):
    pass