"""
Network interface telemetry repair using redundant signals and invariants.

Plan (Hodor-style):
1) Signal collection: read local + peer signals
2) Signal hardening: fuse redundant signals using link symmetry (R3)
3) Dynamic checking: enforce interface consistency and router-level conservation (R1) by
   adjusting confidences (not values) to keep repairs conservative and well-calibrated.
"""
# EVOLVE-BLOCK-START
from typing import Dict, Any, Tuple, List


def repair_network_telemetry(telemetry: Dict[str, Dict[str, Any]],
                             topology: Dict[str, List[str]]) -> Dict[str, Dict[str, Tuple]]:
    # Tuning constants (research-informed)
    TAU_H = 0.02        # 2% hardening tolerance for timing skew
    BIG_MISMATCH = 0.20 # 20% disagreement -> low confidence
    EPS = 1e-9
    ZERO = 1e-4
    R_WARN = 0.05       # Router imbalance warning threshold

    # Snapshot originals
    originals = {iid: d.copy() for iid, d in telemetry.items()}

    # Build peer map and reciprocity
    peers: Dict[str, str] = {}
    for iid, d in originals.items():
        p = d.get('connected_to')
        if isinstance(p, str):
            peers[iid] = p
    mutual = {i: (peers.get(peers.get(i, ''), '') == i) for i in peers}

    # Helpers
    def to_f(v: Any) -> float:
        try:
            if v is None: return 0.0
            x = float(v)
            return 0.0 if x < 0 else x
        except Exception:
            return 0.0

    def norm_status(s: Any) -> str:
        s = (s or '').strip().lower() if isinstance(s, str) else ''
        return s if s in ('up', 'down') else 'unknown'

    def rel_diff(a: float, b: float) -> float:
        denom = max(EPS, abs(a), abs(b))
        return abs(a - b) / denom

    def pair_conf(a: float, b: float, reciprocal: bool) -> float:
        # Agreement and reciprocity build confidence
        if max(abs(a), abs(b)) < ZERO:
            base = 0.95
        else:
            rd = rel_diff(a, b)
            if rd <= TAU_H:
                base = 0.98
            else:
                base = max(0.05, (1.0 - rd / BIG_MISMATCH) * 0.98)
        return base if reciprocal else base * 0.85

    def fuse_pair(a: float, b: float, s_a: str, s_b: str, reciprocal: bool) -> Tuple[float, float]:
        # Harden two redundant measurements into one value with a confidence estimate.
        if b is None:
            # No redundancy
            return a, 0.4
        if max(abs(a), abs(b)) < ZERO:
            return 0.0, 0.95
        rd = rel_diff(a, b)
        # Preserve already-consistent signals (leave correct telemetry unchanged)
        if rd <= TAU_H:
            return a, pair_conf(a, b, reciprocal)
        # If one side reports near-zero and the other not, prefer the side that claims 'up'
        if min(abs(a), abs(b)) < ZERO and max(abs(a), abs(b)) >= ZERO:
            chosen = b if abs(b) > abs(a) else a
            # Prefer non-zero if either side claims up, else prefer zero
            if not (s_a == 'up' or s_b == 'up'):
                chosen = 0.0
            return chosen, max(0.6, pair_conf(a, b, reciprocal) * 0.9)
        # Otherwise, robust combine (average of two)
        return 0.5 * (a + b), pair_conf(a, b, reciprocal)

    # First pass: link hardening (R3)
    hardened = {}   # iid -> {'rx': v, 'tx': v, 'crx': c, 'ctx': c}
    prelim_status = {}
    for iid, d in originals.items():
        rx0 = to_f(d.get('rx_rate'))
        tx0 = to_f(d.get('tx_rate'))
        s0 = norm_status(d.get('interface_status'))
        pid = peers.get(iid)
        prx = ptx = None
        ps = 'unknown'
        recp = mutual.get(iid, False)
        if pid and pid in originals:
            prx = to_f(originals[pid].get('rx_rate'))
            ptx = to_f(originals[pid].get('tx_rate'))
            ps = norm_status(originals[pid].get('interface_status'))

        # Expectations from peer (symmetry): my_tx ≈ peer_rx, my_rx ≈ peer_tx
        tx_h, c_tx = fuse_pair(tx0, prx, s0, ps, recp) if prx is not None else (tx0, 0.35)
        rx_h, c_rx = fuse_pair(rx0, ptx, s0, ps, recp) if ptx is not None else (rx0, 0.35)

        # Preliminary status: up if either side shows traffic, else down
        has_traffic = (rx_h > ZERO or tx_h > ZERO)
        peer_has_traffic = False
        if pid and pid in originals:
            peer_has_traffic = (prx and prx > ZERO) or (ptx and ptx > ZERO)
        s_pre = 'up' if (has_traffic or peer_has_traffic) else 'down'
        if s0 == 'down' and has_traffic:
            s_pre = 'up'
        if s0 == 'up' and not has_traffic and not peer_has_traffic:
            s_pre = 'down'

        hardened[iid] = {'rx': rx_h, 'tx': tx_h, 'crx': c_rx, 'ctx': c_tx}
        prelim_status[iid] = s_pre

    # Second pass: interface consistency across links
    final_status: Dict[str, str] = {}
    for iid, s_pre in prelim_status.items():
        pid = peers.get(iid)
        if pid and pid in prelim_status:
            a = hardened[iid]; b = hardened.get(pid, {'rx': 0.0, 'tx': 0.0})
            if (a['rx'] > ZERO or a['tx'] > ZERO or b.get('rx', 0.0) > ZERO or b.get('tx', 0.0) > ZERO):
                final_status[iid] = 'up'
            else:
                final_status[iid] = 'down'
        else:
            final_status[iid] = s_pre

    # Build router->interfaces from topology if provided, else infer
    if topology:
        router_ifaces = {r: [i for i in ifs if i in hardened] for r, ifs in topology.items()}
    else:
        router_ifaces: Dict[str, List[str]] = {}
        for iid, d in originals.items():
            r = d.get('local_router')
            if isinstance(r, str):
                router_ifaces.setdefault(r, []).append(iid)

    # Package result (apply downing + compute status confidence)
    result: Dict[str, Dict[str, Tuple]] = {}
    for iid, d in originals.items():
        rx_h = hardened[iid]['rx']; tx_h = hardened[iid]['tx']
        c_rx = hardened[iid]['crx']; c_tx = hardened[iid]['ctx']
        s_fin = final_status[iid]

        if s_fin == 'down':
            zero_agree = (rx_h < ZERO and tx_h < ZERO)
            rx_rep = 0.0; tx_rep = 0.0
            zc = 0.95 if zero_agree else 0.75
            c_rx = max(c_rx, zc); c_tx = max(c_tx, zc)
        else:
            rx_rep = rx_h; tx_rep = tx_h

        # Status confidence from link symmetry and peer agreement
        pid = peers.get(iid)
        link_conf = 0.5 * (hardened[iid]['crx'] + hardened[iid]['ctx'])
        if pid and pid in final_status and final_status[pid] == s_fin:
            status_conf = min(1.0, 0.83 + 0.17 * link_conf)
        else:
            status_conf = max(0.45, 0.65 * link_conf)

        rx0 = to_f(d.get('rx_rate')); tx0 = to_f(d.get('tx_rate'))
        s0 = norm_status(d.get('interface_status'))

        result[iid] = {
            'rx_rate': (rx0, float(rx_rep), float(max(0.0, min(1.0, c_rx)))),
            'tx_rate': (tx0, float(tx_rep), float(max(0.0, min(1.0, c_tx)))),
            'interface_status': (s0 if s0 in ('up', 'down') else 'unknown', s_fin, float(max(0.0, min(1.0, status_conf)))),
            # Copy metadata unchanged
            'connected_to': d.get('connected_to'),
            'local_router': d.get('local_router'),
            'remote_router': d.get('remote_router'),
        }

    # Dynamic check: router-level flow conservation (R1)
    # We only adjust confidences to avoid breaking link symmetry; values remain hardened.
    for r, ifs in router_ifaces.items():
        up_ifaces = [i for i in ifs if i in result and result[i]['interface_status'][1] == 'up']
        if not up_ifaces:
            continue
        s_rx = sum(result[i]['rx_rate'][1] for i in up_ifaces)
        s_tx = sum(result[i]['tx_rate'][1] for i in up_ifaces)
        denom = max(EPS, max(s_rx, s_tx))
        imb = abs(s_rx - s_tx) / denom
        if imb <= R_WARN:
            continue
        # Global confidence scale for this router; stronger penalty as imbalance grows.
        # 5% -> ~0.98, 20% -> ~0.85, 40% -> ~0.70
        factor = max(0.7, 1.0 - 0.75 * max(0.0, (imb - R_WARN)))
        for i in up_ifaces:
            rx_o, rx_v, rx_c = result[i]['rx_rate']
            tx_o, tx_v, tx_c = result[i]['tx_rate']
            st_o, st_v, st_c = result[i]['interface_status']
            result[i]['rx_rate'] = (rx_o, rx_v, float(max(0.0, min(1.0, rx_c * factor))))
            result[i]['tx_rate'] = (tx_o, tx_v, float(max(0.0, min(1.0, tx_c * factor))))
            result[i]['interface_status'] = (st_o, st_v, float(max(0.0, min(1.0, st_c * (0.95 + 0.05 * factor)))))

    return result

# EVOLVE-BLOCK-END


def run_repair(telemetry: Dict[str, Dict[str, Any]], topology: Dict[str, List[str]]) -> Dict[str, Any]:
    return repair_network_telemetry(telemetry, topology)