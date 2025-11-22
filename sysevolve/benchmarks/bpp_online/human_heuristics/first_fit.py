def select_bin(existing_bins_snapshot, item_size_to_add):
    for b in existing_bins_snapshot:
        if (b.remaining_space >= item_size_to_add):
            return b.id
    assert False

def update_after_select(existing_bins_snapshot, item_size_added, bin_id_selected):
    pass