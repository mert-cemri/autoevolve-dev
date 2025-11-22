# EVOLVE-BLOCK-START

m_key_frequency = dict()
m_key_ts = dict()

def evict(cache_snapshot, obj):
    '''
    This function defines how the algorithm chooses the eviction victim.
    - Args:
        - `cache_snapshot`: A snapshot of the current cache state.
        - `obj`: The new object that needs to be inserted into the cache.
    - Return:
        - `candid_obj_key`: The key of the cached object that will be evicted to make room for `obj`.
    '''
    candid_obj_key = None
    candid_obj_key = min(m_key_frequency.keys(), key=lambda k: (m_key_frequency[k], m_key_ts[k]))
    return candid_obj_key

def update_after_hit(cache_snapshot, obj):
    '''
    This function defines how the algorithm update the metadata it maintains immediately after a cache hit.
    - Args:
        - `cache_snapshot`: A snapshot of the current cache state.
        - `obj`: The object accessed during the cache hit.
    - Return: `None`
    '''
    assert obj.key in m_key_frequency
    assert obj.key in m_key_ts
    m_key_frequency[obj.key] += 1
    m_key_ts[obj.key] = cache_snapshot.access_count

def update_after_insert(cache_snapshot, obj):
    '''
    This function defines how the algorithm updates the metadata it maintains immediately after inserting a new object into the cache.
    - Args:
        - `cache_snapshot`: A snapshot of the current cache state.
        - `obj`: The object that was just inserted into the cache.
    - Return: `None`
    '''
    assert obj.key not in m_key_frequency
    assert obj.key not in m_key_ts
    m_key_frequency[obj.key] = 1
    m_key_ts[obj.key] = cache_snapshot.access_count

def update_after_evict(cache_snapshot, obj, evicted_obj):
    '''
    This function defines how the algorithm updates the metadata it maintains immediately after evicting the victim.
    - Args:
        - `cache_snapshot`: A snapshot of the current cache state.
        - `obj`: The object to be inserted into the cache.
        - `evicted_obj`: The object that was just evicted from the cache.
    - Return: `None`
    '''
    assert obj.key not in m_key_frequency
    assert obj.key not in m_key_ts
    assert evicted_obj.key in m_key_frequency
    assert evicted_obj.key in m_key_ts
    m_key_frequency.pop(evicted_obj.key)
    m_key_ts.pop(evicted_obj.key)

# EVOLVE-BLOCK-END