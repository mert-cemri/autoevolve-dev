"""
Simple network interface telemetry repair.

Repairs counters using redundant signals (peer interfaces) and validates status.
Confidence reflects redundancy agreement and invariant checks.
"""
# EVOLVE-BLOCK-START
from typing import Dict, Any, Tuple, List


def repair_network_telemetry(telemetry: Dict[str, Dict[str, Any]],
                             topology: Dict[str, List[str]]) -> Dict[str, Dict[str, Tuple]]:
    """
    Repair network interface telemetry by hardening with peer signals and sanity checks.

    Returns:
        Dictionary with same structure but values become tuples of:
        (original_value, repaired_value, confidence_score)
    """

    # Thresholds from research and practical guardrails
    TAU_H = 0.02   # 2% hardening tolerance
    BIG_MISMATCH = 0.20  # 20% mismatch implies low confidence
    EPS = 1e-6

    # Precompute peer lookup and originals snapshot
    originals = {iid: data.copy() for iid, data in telemetry.items()}
    peers: Dict[str, str] = {}
    for iid, data in originals.items():
        peer = data.get('connected_to')
        if isinstance(peer, str):
            peers[iid] = peer

    # Helper functions
    def to_float(v: Any) -> float:
        try:
            if v is None:
                return 0.0
            return float(v)
        except Exception:
            return 0.0

    def norm_status(s: Any) -> str:
        s = (s or '').strip().lower() if isinstance(s, str) else ''
        if s in ('up', 'down'):
            return s
        return 'unknown'

    def rel_diff(a: float, b: float) -> float:
        denom = max(EPS, abs(a), abs(b))
        return abs(a - b) / denom

    def combine_peer(a: float, b: float) -> float:
        # Robust combine of two redundant measurements (median of two values == average)
        return 0.5 * (a + b)

    def pair_conf(a: float, b: float) -> float:
        # Confidence from how well redundant signals agree
        if max(abs(a), abs(b)) < 1e-4:
            return 0.95  # both ~0 agree strongly
        rd = rel_diff(a, b)
        if rd <= TAU_H:
            return 0.98
        # Linearly decay to zero confidence at BIG_MISMATCH
        c = max(0.0, 1.0 - rd / BIG_MISMATCH)
        # Keep a small floor to avoid absolute zero unless completely off
        return max(0.05, c * 0.98)

    # First pass: compute hardened rates using link symmetry (R3)
    hardened_rates = {}  # iid -> dict(rx, tx, base_conf_rx, base_conf_tx)
    prelim_status = {}   # iid -> status guess before reconciliation
    for iid, data in originals.items():
        rx0 = to_float(data.get('rx_rate'))
        tx0 = to_float(data.get('tx_rate'))
        s0 = norm_status(data.get('interface_status'))
        peer_id = peers.get(iid)
        prx = ptx = None
        ps = 'unknown'
        if peer_id and peer_id in originals:
            prx = to_float(originals[peer_id].get('rx_rate'))
            ptx = to_float(originals[peer_id].get('tx_rate'))
            ps = norm_status(originals[peer_id].get('interface_status'))

        # Expectation from peer (R3): my_tx ≈ their_rx, my_rx ≈ their_tx
        tx_exp = prx if prx is not None else None
        rx_exp = ptx if ptx is not None else None

        # Hardened values
        if tx_exp is not None:
            tx_h = combine_peer(tx0, tx_exp)
            c_tx = pair_conf(tx0, tx_exp)
        else:
            tx_h = tx0
            c_tx = 0.4  # no redundancy, lower confidence

        if rx_exp is not None:
            rx_h = combine_peer(rx0, rx_exp)
            c_rx = pair_conf(rx0, rx_exp)
        else:
            rx_h = rx0
            c_rx = 0.4

        # Preliminary status decision using counters and both ends
        # - If both ends counters ~0 => down; else up
        has_traffic = (abs(rx_h) > 1e-4 or abs(tx_h) > 1e-4)
        peer_has_traffic = False
        if peer_id and peer_id in originals:
            # peer hardened estimate (symmetry) for traffic indication
            peer_tx_exp = to_float(originals[peer_id].get('tx_rate'))
            peer_rx_exp = to_float(originals[peer_id].get('rx_rate'))
            peer_has_traffic = (abs(peer_tx_exp) > 1e-4 or abs(peer_rx_exp) > 1e-4)

        if not has_traffic and not peer_has_traffic:
            s_pre = 'down'
        else:
            s_pre = 'up'
        # If the interface claims down but shows non-zero hardened counters, lift to up
        if s0 == 'down' and has_traffic:
            s_pre = 'up'
        # If interface claims up but both sides are effectively zero, set down
        if s0 == 'up' and not has_traffic and not peer_has_traffic:
            s_pre = 'down'

        hardened_rates[iid] = {'rx': rx_h, 'tx': tx_h, 'c_rx': c_rx, 'c_tx': c_tx}
        prelim_status[iid] = s_pre

    # Second pass: reconcile status across connected pairs (Interface Consistency)
    final_status = {}
    for iid, s_pre in prelim_status.items():
        peer_id = peers.get(iid)
        if peer_id and peer_id in prelim_status:
            # If either side observes traffic (via hardened), prefer 'up'
            a = hardened_rates[iid]
            b = hardened_rates.get(peer_id, {'rx': 0.0, 'tx': 0.0})
            if (abs(a['rx']) > 1e-4 or abs(a['tx']) > 1e-4 or
                abs(b.get('rx', 0.0)) > 1e-4 or abs(b.get('tx', 0.0)) > 1e-4):
                final_status[iid] = 'up'
            else:
                final_status[iid] = 'down'
        else:
            final_status[iid] = s_pre

    # Prepare result with confidences; if status is down, zero counters
    result: Dict[str, Dict[str, Tuple]] = {}
    for iid, data in originals.items():
        rx_h = hardened_rates[iid]['rx']
        tx_h = hardened_rates[iid]['tx']
        c_rx = hardened_rates[iid]['c_rx']
        c_tx = hardened_rates[iid]['c_tx']
        s_fin = final_status[iid]

        rx0 = to_float(data.get('rx_rate'))
        tx0 = to_float(data.get('tx_rate'))
        s0 = norm_status(data.get('interface_status'))

        # If final status is down, force counters to zero and raise confidence (strong invariant)
        if s_fin == 'down':
            rx_rep = 0.0
            tx_rep = 0.0
            # High confidence if both ends agreed on near-zero; otherwise moderate
            z_factor = 0.95 if (abs(rx_h) < 1e-4 and abs(tx_h) < 1e-4) else 0.7
            c_rx = max(c_rx, z_factor)
            c_tx = max(c_tx, z_factor)
        else:
            rx_rep = rx_h
            tx_rep = tx_h

        # Status confidence:
        # Start from how well link symmetry holds overall (avg of rx/tx pair confs)
        peer_id = peers.get(iid)
        link_conf = 0.5 * (hardened_rates[iid]['c_rx'] + hardened_rates[iid]['c_tx'])
        # Boost if peer exists and has same final decision
        if peer_id and peer_id in final_status and final_status[peer_id] == s_fin:
            status_conf = min(1.0, 0.85 + 0.15 * link_conf)
        else:
            status_conf = max(0.5, 0.7 * link_conf)

        # Package per-interface result
        repaired = {
            'rx_rate': (rx0, float(rx_rep), float(max(0.0, min(1.0, c_rx)))),
            'tx_rate': (tx0, float(tx_rep), float(max(0.0, min(1.0, c_tx)))),
            'interface_status': (s0 if s0 in ('up', 'down') else 'unknown', s_fin, float(max(0.0, min(1.0, status_conf)))),
            # Copy metadata unchanged
            'connected_to': data.get('connected_to'),
            'local_router': data.get('local_router'),
            'remote_router': data.get('remote_router'),
        }
        result[iid] = repaired

    # Light-touch topology-based consistency check (router-level flow conservation R1)
    # We do NOT modify counters here to avoid breaking link symmetry across routers.
    # Instead we gently down-weight confidences on routers with large RX/TX imbalance.
    router_ifaces = topology or {}
    for router_id, ifaces in router_ifaces.items():
        # Sum repaired rates for interfaces that belong to this router
        s_rx = s_tx = 0.0
        present_ifaces = [i for i in ifaces if i in result]
        if not present_ifaces:
            continue
        for i in present_ifaces:
            rx_rep = result[i]['rx_rate'][1]
            tx_rep = result[i]['tx_rate'][1]
            s_rx += rx_rep
            s_tx += tx_rep
        # If imbalance > 15%, reduce confidences slightly on that router
        denom = max(EPS, max(s_rx, s_tx))
        imbalance = abs(s_rx - s_tx) / denom
        if imbalance > 0.15:
            factor = max(0.7, 1.0 - (imbalance - 0.15))  # e.g., at 25% -> factor ~0.9
            for i in present_ifaces:
                rx_o, rx_v, rx_c = result[i]['rx_rate']
                tx_o, tx_v, tx_c = result[i]['tx_rate']
                st_o, st_v, st_c = result[i]['interface_status']
                result[i]['rx_rate'] = (rx_o, rx_v, float(max(0.0, min(1.0, rx_c * factor))))
                result[i]['tx_rate'] = (tx_o, tx_v, float(max(0.0, min(1.0, tx_c * factor))))
                # Status confidence adjusted slightly as well
                result[i]['interface_status'] = (st_o, st_v, float(max(0.0, min(1.0, st_c * (0.95 + 0.05 * factor)))))

    return result

# EVOLVE-BLOCK-END


def run_repair(telemetry: Dict[str, Dict[str, Any]], topology: Dict[str, List[str]]) -> Dict[str, Any]:
    """
    Main entry point that will be called by the OpenEvolve evaluator.
    """
    return repair_network_telemetry(telemetry, topology)