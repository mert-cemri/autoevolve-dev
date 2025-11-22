def select_bin(existing_bins_snapshot, item_size_to_add):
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
    pass