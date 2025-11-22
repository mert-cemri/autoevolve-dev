# EVOLVE-BLOCK-START

clock_list = []
clock_ptr = 0
m_key_freq = {}

def evict(cache_snapshot, obj):
    '''
    This function defines how the algorithm chooses the eviction victim.
    - Args:
        - `cache_snapshot`: A snapshot of the current cache state.
        - `obj`: The new object that needs to be inserted into the cache.
    - Return:
        - `candid_obj_key`: The key of the cached object that will be evicted to make room for `obj`.
    '''
    global clock_ptr
    while True:
        cur_key = clock_list[clock_ptr]
        if m_key_freq[cur_key] == 0:
            return cur_key
        else:
            m_key_freq[cur_key] = 0
            clock_ptr = (clock_ptr + 1) % cache_snapshot.capacity

def update_after_hit(cache_snapshot, obj):
    '''
    This function defines how the algorithm update the metadata it maintains immediately after a cache hit.
    - Args:
        - `cache_snapshot`: A snapshot of the current cache state.
        - `obj`: The object accessed during the cache hit.
    - Return: `None`
    '''
    m_key_freq[obj.key] = 1

def update_after_insert(cache_snapshot, obj):
    '''
    This function defines how the algorithm updates the metadata it maintains immediately after inserting a new object into the cache.
    - Args:
        - `cache_snapshot`: A snapshot of the current cache state.
        - `obj`: The object that was just inserted into the cache.
    - Return: `None`
    '''
    global clock_ptr
    clock_list.insert(clock_ptr, obj.key)
    m_key_freq[obj.key] = 0
    clock_ptr = (clock_ptr + 1) % cache_snapshot.capacity

def update_after_evict(cache_snapshot, obj, evicted_obj):
    '''
    This function defines how the algorithm updates the metadata it maintains immediately after evicting the victim.
    - Args:
        - `cache_snapshot`: A snapshot of the current cache state.
        - `obj`: The object to be inserted into the cache.
        - `evicted_obj`: The object that was just evicted from the cache.
    - Return: `None`
    '''
    del m_key_freq[evicted_obj.key]
    clock_list.remove(evicted_obj.key)

# EVOLVE-BLOCK-END