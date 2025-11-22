def select_bin(existing_bins_snapshot, item_size_to_add):
    last_bin = existing_bins_snapshot[-1]
    if last_bin.remaining_space >= item_size_to_add:
        return last_bin.id
    else:
        return -1

def update_after_select(existing_bins_snapshot, item_size_added, bin_id_selected):
    pass