"""
Network interface telemetry repair using redundancy hardening.

Implements a compact Hodor-inspired approach:
- Signal collection: rely on both ends of each link (connected_to)
- Signal hardening: enforce link symmetry and zero-on-down invariant
- Dynamic checking: status/counter consistency (activity implies up)

Note on topology use:
- We primarily use per-link redundancy because it provides the strongest constraints.
- Router-level flow conservation (Σrx ≈ Σtx) is powerful but introduces coupled
  adjustments across many interfaces; to keep repairs stable and simple here, we
  omit router-wide scaling.
"""
# EVOLVE-BLOCK-START
from typing import Dict, Any, Tuple, List


def _clamp(x: float, lo: float, hi: float) -> float:
    return hi if x > hi else lo if x < lo else x


def repair_network_telemetry(telemetry: Dict[str, Dict[str, Any]],
                             topology: Dict[str, List[str]]) -> Dict[str, Dict[str, Tuple]]:
    TAU_H = 0.02        # hardening threshold (~2% relative mismatch)
    ZERO_THR = 1e-3     # Mbps effectively zero
    ONE_SIDED_RATIO = 0.1  # threshold to detect one-sided zero-ish corruption

    def nzero(x: Any) -> float:
        # Normalize numeric, clamp negatives to zero
        try:
            v = float(x)
        except Exception:
            v = 0.0
        return 0.0 if v < 0.0 else v

    # Harden a redundant pair representing the same physical flow (A->B or B->A)
    # v1 and v2 are two measurements of the same quantity from opposite ends:
    # choose a robust fused value and a calibrated confidence.
    def harden_pair(v1: float, v2: float) -> Tuple[float, float]:
        a = nzero(v1)
        b = nzero(v2)
        maxv = max(abs(a), abs(b), ZERO_THR)
        rel_diff = abs(a - b) / maxv

        if maxv <= ZERO_THR:
            # Both effectively zero
            return 0.0, 0.9

        # Case 1: Agreement within TAU_H -> keep the stronger signal to avoid dampening
        if rel_diff <= TAU_H:
            rep = a if abs(a) >= abs(b) else b
            return rep, 0.95

        # Case 2: One-sided near-zero corruption -> trust the larger signal
        mn, mx = (abs(a), abs(b)) if abs(a) <= abs(b) else (abs(b), abs(a))
        if mn <= ONE_SIDED_RATIO * mx and mx > 5 * ZERO_THR:
            rep = a if abs(a) > abs(b) else b
            # Confidence reflects asymmetry (good evidence) but guard against overconfidence
            conf = _clamp(0.9 - 0.5 * rel_diff, 0.5, 0.9)
            return rep, conf

        # Case 3: General disagreement -> denoise via midpoint, confidence degrades with mismatch
        rep = 0.5 * (a + b)
        conf = _clamp(1.0 - rel_diff, 0.2, 0.9)
        return rep, conf

    repaired: Dict[str, Dict[str, Any]] = {}
    processed = set()
    t = telemetry

    for iface_id in list(t.keys()):
        if iface_id in processed:
            continue

        me = t.get(iface_id, {})
        peer_id = me.get('connected_to')
        peer = t.get(peer_id) if peer_id in t else None

        my_status = me.get('interface_status', 'up')
        my_rx = nzero(me.get('rx_rate', 0.0))
        my_tx = nzero(me.get('tx_rate', 0.0))

        if iface_id not in repaired:
            repaired[iface_id] = {}

        # No peer info: enforce basic invariants only
        if peer is None:
            rep_status = my_status
            rep_rx, rep_tx = my_rx, my_tx
            crx = ctx = 0.3
            st_conf = 0.8

            if rep_status == 'down':
                rep_rx = 0.0
                rep_tx = 0.0
                crx = ctx = 0.95

            repaired[iface_id]['interface_status'] = (my_status, rep_status, st_conf)
            repaired[iface_id]['rx_rate'] = (my_rx, rep_rx, crx)
            repaired[iface_id]['tx_rate'] = (my_tx, rep_tx, ctx)
            repaired[iface_id]['connected_to'] = me.get('connected_to')
            repaired[iface_id]['local_router'] = me.get('local_router')
            repaired[iface_id]['remote_router'] = me.get('remote_router')
            processed.add(iface_id)
            continue

        # Peer present: use redundancy and symmetry
        peer_status = peer.get('interface_status', 'up')
        peer_rx = nzero(peer.get('rx_rate', 0.0))
        peer_tx = nzero(peer.get('tx_rate', 0.0))

        my_active = (max(my_rx, my_tx) > ZERO_THR)
        peer_active = (max(peer_rx, peer_tx) > ZERO_THR)

        # Status repair: activity implies up (do not flip up->down)
        rep_my_status = my_status
        rep_peer_status = peer_status
        status_changed = False
        if my_active or peer_active:
            if my_status == 'down':
                rep_my_status = 'up'
                status_changed = True
            if peer_status == 'down':
                rep_peer_status = 'up'
                status_changed = True

        if status_changed:
            st_conf_me = 0.95 if (my_active and peer_active) else 0.85
            st_conf_peer = st_conf_me
        else:
            st_conf_me = 0.8
            st_conf_peer = 0.8

        # If either side is down after repair, both directions must be zero
        if rep_my_status == 'down' or rep_peer_status == 'down':
            rep_ab = rep_ba = 0.0
            conf_ab = conf_ba = 0.95
        else:
            # Enforce link symmetry in both directions
            rep_ab, conf_ab = harden_pair(my_tx, peer_rx)  # flow A->B
            rep_ba, conf_ba = harden_pair(peer_tx, my_rx)  # flow B->A

        # Map back to per-interface counters
        # A (me)
        repaired[iface_id]['interface_status'] = (my_status, rep_my_status, st_conf_me)
        repaired[iface_id]['tx_rate'] = (my_tx, rep_ab, conf_ab)
        repaired[iface_id]['rx_rate'] = (my_rx, rep_ba, conf_ba)
        repaired[iface_id]['connected_to'] = me.get('connected_to')
        repaired[iface_id]['local_router'] = me.get('local_router')
        repaired[iface_id]['remote_router'] = me.get('remote_router')

        # B (peer)
        if peer_id not in repaired:
            repaired[peer_id] = {}
        repaired[peer_id]['interface_status'] = (peer_status, rep_peer_status, st_conf_peer)
        repaired[peer_id]['tx_rate'] = (peer_tx, rep_ba, conf_ba)
        repaired[peer_id]['rx_rate'] = (peer_rx, rep_ab, conf_ab)
        repaired[peer_id]['connected_to'] = peer.get('connected_to')
        repaired[peer_id]['local_router'] = peer.get('local_router')
        repaired[peer_id]['remote_router'] = peer.get('remote_router')

        processed.add(iface_id)
        processed.add(peer_id)

    # Pass-through any remaining (safety)
    for iface_id, me in t.items():
        if iface_id in repaired:
            continue
        my_status = me.get('interface_status', 'up')
        my_rx = nzero(me.get('rx_rate', 0.0))
        my_tx = nzero(me.get('tx_rate', 0.0))
        rep_rx, rep_tx = my_rx, my_tx
        crx = ctx = 0.3
        if my_status == 'down':
            rep_rx = rep_tx = 0.0
            crx = ctx = 0.95
        repaired[iface_id] = {
            'interface_status': (my_status, my_status, 0.8),
            'rx_rate': (my_rx, rep_rx, crx),
            'tx_rate': (my_tx, rep_tx, ctx),
            'connected_to': me.get('connected_to'),
            'local_router': me.get('local_router'),
            'remote_router': me.get('remote_router'),
        }

    return repaired

# EVOLVE-BLOCK-END


def run_repair(telemetry: Dict[str, Dict[str, Any]], topology: Dict[str, List[str]]) -> Dict[str, Any]:
    # Main entry point used by evaluator
    return repair_network_telemetry(telemetry, topology)