"""
Network telemetry repair with per-link hardening + router-wide median-ratio consensus.

Hodor:
- Signal collection: use both ends of each link
- Signal hardening: enforce link symmetry and zero-on-down
- Dynamic checking: activity implies 'up' (never flip up->down)

Breakthrough: Detect correlated router-wide scaling using median-ratio consensus
via numpy.percentile, then apply a blended corrective multiplier per router.
"""
from typing import Dict, Any, Tuple, List
import numpy as np


def _clamp(x: float, lo: float, hi: float) -> float:
    return hi if x > hi else lo if x < lo else x


def repair_network_telemetry(telemetry: Dict[str, Dict[str, Any]],
                             topology: Dict[str, List[str]]) -> Dict[str, Dict[str, Tuple]]:
    TAU_H = 0.02      # per-link skew tolerance
    ZERO_THR = 1e-3   # effectively zero Mbps
    ONE_SIDED_RATIO = 0.1
    ALPHA = 0.8       # blend for router-wide correction
    MED_DEV = 0.30    # apply router-wide correction if |median-1| > 0.30
    IQR_MAX = 0.15    # require tight consensus
    MIN_SAMPLES = 3
    SCALE_MIN, SCALE_MAX = 0.5, 2.0

    def nzero(x: Any) -> float:
        try:
            v = float(x)
        except Exception:
            v = 0.0
        return 0.0 if v < 0.0 else v

    # Harden a redundant pair representing the same physical flow (A->B or B->A)
    # Return (repaired_value, confidence).
    def harden_pair(v1: float, v2: float) -> Tuple[float, float]:
        a = nzero(v1); b = nzero(v2)
        maxv = max(abs(a), abs(b), ZERO_THR)
        rel = abs(a - b) / maxv

        if maxv <= ZERO_THR:
            return 0.0, 0.9

        if rel <= TAU_H:
            rep = a if abs(a) >= abs(b) else b
            return rep, 0.95

        mn, mx = (abs(a), abs(b)) if abs(a) <= abs(b) else (abs(b), abs(a))
        if mn <= ONE_SIDED_RATIO * mx and mx > 5 * ZERO_THR:
            rep = a if abs(a) > abs(b) else b
            return rep, _clamp(0.9 - 0.5 * rel, 0.5, 0.9)

        rep = 0.5 * (a + b)
        return rep, _clamp(1.0 - rel, 0.2, 0.9)

    # 1) Detect router-wide correlated scaling using raw (pre-repair) ratios
    router_ratios: Dict[str, List[float]] = {}
    iface_router: Dict[str, str] = {}
    for iid, it in telemetry.items():
        iface_router[iid] = it.get('local_router')
    for iid, it in telemetry.items():
        peer_id = it.get('connected_to')
        if not peer_id or peer_id not in telemetry:
            continue
        rtr = iface_router.get(iid)
        if not rtr:
            continue
        my_tx = nzero(it.get('tx_rate', 0.0))
        peer_rx = nzero(telemetry[peer_id].get('rx_rate', 0.0))
        if my_tx > ZERO_THR and peer_rx > ZERO_THR:
            router_ratios.setdefault(rtr, []).append(my_tx / max(peer_rx, ZERO_THR))

    # Compute per-router blended scale factors and confidence bumps
    router_scale: Dict[str, float] = {}
    router_conf: Dict[str, float] = {}
    for rtr, ratios in router_ratios.items():
        if len(ratios) < MIN_SAMPLES:
            router_scale[rtr] = 1.0
            router_conf[rtr] = 0.0
            continue
        p25, p50, p75 = np.percentile(ratios, [25, 50, 75])
        iqr = float(p75 - p25)
        med = float(p50)
        dev = abs(med - 1.0)
        if dev > MED_DEV and iqr <= IQR_MAX:
            mult = _clamp(1.0 / med, SCALE_MIN, SCALE_MAX)
            scale = (1 - ALPHA) + ALPHA * mult
            # Confidence bump tied to consensus tightness and correction modesty
            iqr_s = _clamp((IQR_MAX - iqr) / IQR_MAX, 0.0, 1.0)
            mag_s = _clamp(1.0 - (dev - MED_DEV) / (SCALE_MAX - 1.0), 0.0, 1.0)
            supp_s = _clamp((len(ratios) - (MIN_SAMPLES - 1)) / 6.0, 0.0, 1.0)
            bump = 0.25 * iqr_s * mag_s * supp_s
            router_scale[rtr] = scale
            router_conf[rtr] = bump
        else:
            router_scale[rtr] = 1.0
            router_conf[rtr] = 0.0

    repaired: Dict[str, Dict[str, Any]] = {}
    processed = set()
    t = telemetry

    # 2) Apply per-link hardening on router-scaled values and produce outputs
    for iface_id in list(t.keys()):
        if iface_id in processed:
            continue

        me = t.get(iface_id, {})
        peer_id = me.get('connected_to')
        peer = t.get(peer_id) if peer_id in t else None

        my_status = me.get('interface_status', 'up')
        rtr_me = iface_router.get(iface_id)
        s_me = router_scale.get(rtr_me, 1.0)
        bump_me = router_conf.get(rtr_me, 0.0)
        my_rx_raw = nzero(me.get('rx_rate', 0.0))
        my_tx_raw = nzero(me.get('tx_rate', 0.0))
        my_rx = my_rx_raw * s_me
        my_tx = my_tx_raw * s_me

        if iface_id not in repaired:
            repaired[iface_id] = {}

        if peer is None:
            rep_status = my_status
            rep_rx, rep_tx = my_rx, my_tx
            crx = _clamp(0.3 + bump_me, 0.3, 0.98)
            ctx = crx
            st_conf = 0.8
            if rep_status == 'down':
                rep_rx = rep_tx = 0.0
                crx = ctx = 0.95
            repaired[iface_id]['interface_status'] = (my_status, rep_status, st_conf)
            repaired[iface_id]['rx_rate'] = (my_rx_raw, rep_rx, crx)
            repaired[iface_id]['tx_rate'] = (my_tx_raw, rep_tx, ctx)
            repaired[iface_id]['connected_to'] = me.get('connected_to')
            repaired[iface_id]['local_router'] = me.get('local_router')
            repaired[iface_id]['remote_router'] = me.get('remote_router')
            processed.add(iface_id)
            continue

        peer_status = peer.get('interface_status', 'up')
        rtr_peer = iface_router.get(peer_id)
        s_peer = router_scale.get(rtr_peer, 1.0)
        bump_peer = router_conf.get(rtr_peer, 0.0)
        peer_rx_raw = nzero(peer.get('rx_rate', 0.0))
        peer_tx_raw = nzero(peer.get('tx_rate', 0.0))
        peer_rx = peer_rx_raw * s_peer
        peer_tx = peer_tx_raw * s_peer

        my_active = (max(my_rx, my_tx) > ZERO_THR)
        peer_active = (max(peer_rx, peer_tx) > ZERO_THR)

        rep_my_status = my_status
        rep_peer_status = peer_status
        status_changed = False
        if my_active or peer_active:
            if my_status == 'down':
                rep_my_status = 'up'; status_changed = True
            if peer_status == 'down':
                rep_peer_status = 'up'; status_changed = True

        if rep_my_status == 'down' or rep_peer_status == 'down':
            rep_ab = rep_ba = 0.0
            conf_ab = conf_ba = 0.95
        else:
            rep_ab, conf_ab = harden_pair(my_tx, peer_rx)  # my_tx ≈ peer_rx
            rep_ba, conf_ba = harden_pair(peer_tx, my_rx)  # peer_tx ≈ my_rx
            conf_ab = _clamp(conf_ab + 0.5 * (bump_me + bump_peer), 0.2, 0.98)
            conf_ba = _clamp(conf_ba + 0.5 * (bump_me + bump_peer), 0.2, 0.98)

        if status_changed:
            st_conf_me = 0.95 if (my_active and peer_active) else 0.85
            st_conf_peer = st_conf_me
        else:
            st_conf_me = 0.8
            st_conf_peer = 0.8

        # A (me)
        repaired[iface_id]['interface_status'] = (my_status, rep_my_status, st_conf_me)
        repaired[iface_id]['tx_rate'] = (my_tx_raw, rep_ab, conf_ab)
        repaired[iface_id]['rx_rate'] = (my_rx_raw, rep_ba, conf_ba)
        repaired[iface_id]['connected_to'] = me.get('connected_to')
        repaired[iface_id]['local_router'] = me.get('local_router')
        repaired[iface_id]['remote_router'] = me.get('remote_router')

        # B (peer)
        if peer_id not in repaired:
            repaired[peer_id] = {}
        repaired[peer_id]['interface_status'] = (peer_status, rep_peer_status, st_conf_peer)
        repaired[peer_id]['tx_rate'] = (peer_tx_raw, rep_ba, conf_ba)
        repaired[peer_id]['rx_rate'] = (peer_rx_raw, rep_ab, conf_ab)
        repaired[peer_id]['connected_to'] = peer.get('connected_to')
        repaired[peer_id]['local_router'] = peer.get('local_router')
        repaired[peer_id]['remote_router'] = peer.get('remote_router')

        processed.add(iface_id)
        processed.add(peer_id)

    # 3) Safety pass-through for any remaining interfaces
    for iface_id, me in t.items():
        if iface_id in repaired:
            continue
        my_status = me.get('interface_status', 'up')
        rtr = iface_router.get(iface_id)
        s = router_scale.get(rtr, 1.0)
        bump = router_conf.get(rtr, 0.0)
        my_rx_raw = nzero(me.get('rx_rate', 0.0))
        my_tx_raw = nzero(me.get('tx_rate', 0.0))
        my_rx = my_rx_raw * s
        my_tx = my_tx_raw * s
        rep_rx, rep_tx = my_rx, my_tx
        crx = ctx = _clamp(0.3 + bump, 0.3, 0.98)
        if my_status == 'down':
            rep_rx = rep_tx = 0.0
            crx = ctx = 0.95
        repaired[iface_id] = {
            'interface_status': (my_status, my_status, 0.8),
            'rx_rate': (my_rx_raw, rep_rx, crx),
            'tx_rate': (my_tx_raw, rep_tx, ctx),
            'connected_to': me.get('connected_to'),
            'local_router': me.get('local_router'),
            'remote_router': me.get('remote_router'),
        }

    return repaired


def run_repair(telemetry: Dict[str, Dict[str, Any]], topology: Dict[str, List[str]]) -> Dict[str, Any]:
    return repair_network_telemetry(telemetry, topology)