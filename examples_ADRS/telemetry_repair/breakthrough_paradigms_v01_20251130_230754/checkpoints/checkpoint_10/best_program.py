"""
Network interface telemetry repair using redundant invariants.

Implements a three-step approach:
1) Link hardening (symmetry: my_tx ~= their_rx and my_rx ~= their_tx)
2) Router flow conservation (Σin ~= Σout per router, softly enforced)
3) Confidence from agreement of redundant signals and size of corrections
"""
# EVOLVE-BLOCK-START
from typing import Dict, Any, Tuple, List


def repair_network_telemetry(telemetry: Dict[str, Dict[str, Any]],
                             topology: Dict[str, List[str]]) -> Dict[str, Dict[str, Tuple]]:
    # Helpers
    EPS = 1e-3          # activity threshold (Mbps)
    TAU = 0.02          # hardening threshold (~2%)
    MAX_SCALE = 0.08    # cap router scaling to +/-8%

    def f2(x: Any) -> float:
        try:
            v = float(x)
            return v if v >= 0.0 else 0.0
        except Exception:
            return 0.0

    def active(rx: float, tx: float) -> bool:
        return (rx > EPS) or (tx > EPS)

    def rdiff(a: float, b: float) -> float:
        m = max(a, b, EPS)
        return abs(a - b) / m

    # Build peer map
    peer_of: Dict[str, str] = {}
    for iid, d in telemetry.items():
        p = d.get("connected_to")
        if isinstance(p, str):
            peer_of[iid] = p

    # Build router -> interfaces from topology, with fallback to local_router fields
    router_ifaces: Dict[str, List[str]] = {}
    for r, ifs in (topology or {}).items():
        router_ifaces[r] = list(ifs)
    for iid, d in telemetry.items():
        r = d.get("local_router")
        if r is not None:
            router_ifaces.setdefault(r, [])
            if iid not in router_ifaces[r]:
                router_ifaces[r].append(iid)

    # Initial state
    orig_rx, orig_tx, orig_st = {}, {}, {}
    rid_of: Dict[str, Any] = {}
    for iid, d in telemetry.items():
        orig_rx[iid] = f2(d.get("rx_rate", 0.0))
        orig_tx[iid] = f2(d.get("tx_rate", 0.0))
        s = d.get("interface_status", "unknown")
        orig_st[iid] = s if s in ("up", "down") else "down"
        rid_of[iid] = d.get("local_router")

    # Pass 1: Link hardening (pair-wise symmetry) + status inference
    rx = dict(orig_rx)
    tx = dict(orig_tx)
    st = dict(orig_st)
    link_conf_rx: Dict[str, float] = {}
    link_conf_tx: Dict[str, float] = {}

    visited = set()
    def recon_pair(a: float, b: float) -> Tuple[float, float, float]:
        # returns a', b', confidence_from_symmetry
        if a <= EPS and b <= EPS:
            return 0.0, 0.0, 0.95
        if a > EPS and b > EPS:
            d = rdiff(a, b)
            if d <= TAU:
                return a, b, max(0.95, 1.0 - d)
            avg = 0.5 * (a + b)
            return avg, avg, max(0.75, 1.0 - min(d, 1.0))
        # one side zero, other positive -> take positive but lower confidence
        pos = max(a, b)
        return pos, pos, 0.75

    for i in telemetry.keys():
        if i in visited:
            continue
        j = peer_of.get(i)
        if j and j in telemetry:
            visited.add(i); visited.add(j)
            # my_tx <-> their_rx
            a1, b1, c1 = recon_pair(tx[i], orig_rx[j])
            tx[i], rx[j] = a1, b1
            link_conf_tx[i] = c1
            link_conf_rx[j] = c1
            # my_rx <-> their_tx
            a2, b2, c2 = recon_pair(rx[i], orig_tx[j])
            rx[i], tx[j] = a2, b2
            link_conf_rx[i] = c2
            link_conf_tx[j] = c2

            # Status from activity; enforce pair consistency
            ai = active(rx[i], tx[i])
            aj = active(rx[j], tx[j])
            if ai or aj:
                st[i] = "up"; st[j] = "up"
            else:
                st[i] = "down"; st[j] = "down"
        else:
            visited.add(i)
            # No peer evidence; keep sanitized values
            link_conf_rx[i] = 0.9 if not active(rx[i], 0.0) else 0.85
            link_conf_tx[i] = 0.9 if not active(0.0, tx[i]) else 0.85
            st[i] = "up" if active(rx[i], tx[i]) else "down"

    # Pass 2: Router flow conservation (soft scaling)
    router_pre_err: Dict[str, float] = {}
    scale_rx_by_iface: Dict[str, float] = {}
    scale_tx_by_iface: Dict[str, float] = {}
    for r, ifs in router_ifaces.items():
        up_ifs = [i for i in ifs if i in rx and st.get(i) == "up"]
        if not up_ifs:
            router_pre_err[r] = 0.0
            continue
        srx = sum(rx[i] for i in up_ifs)
        stx = sum(tx[i] for i in up_ifs)
        if max(srx, stx) <= EPS:
            router_pre_err[r] = 0.0
            continue
        err = abs(srx - stx) / max(srx, stx)
        router_pre_err[r] = err
        if err <= TAU:
            # No scaling needed
            for i in up_ifs:
                scale_rx_by_iface[i] = scale_tx_by_iface[i] = 1.0
            continue
        target = 0.5 * (srx + stx)
        sr = target / max(srx, EPS)
        stc = target / max(stx, EPS)
        # clamp scaling
        sr = max(1.0 - MAX_SCALE, min(1.0 + MAX_SCALE, sr))
        stc = max(1.0 - MAX_SCALE, min(1.0 + MAX_SCALE, stc))
        for i in up_ifs:
            rx[i] *= sr
            tx[i] *= stc
            scale_rx_by_iface[i] = sr
            scale_tx_by_iface[i] = stc
        # Down interfaces remain 0 with implicit scale 1
        for i in ifs:
            scale_rx_by_iface.setdefault(i, 1.0)
            scale_tx_by_iface.setdefault(i, 1.0)

    # Ensure down interfaces have zero counters
    for i in telemetry.keys():
        if st.get(i) == "down":
            rx[i] = 0.0
            tx[i] = 0.0
            scale_rx_by_iface.setdefault(i, 1.0)
            scale_tx_by_iface.setdefault(i, 1.0)

    # Confidence computation utilities
    def sym_err_for_rx(i: str) -> float:
        j = peer_of.get(i)
        if not j or j not in rx:
            return None
        return rdiff(rx[i], tx[j])

    def sym_err_for_tx(i: str) -> float:
        j = peer_of.get(i)
        if not j or j not in rx:
            return None
        return rdiff(tx[i], rx[j])

    def field_conf(i: str, repaired: float, original: float,
                   sym_err: float, scale: float, router_err: float,
                   link_conf_hint: float) -> float:
        c_sym = (1.0 - min(max(sym_err, 0.0), 1.0)) if sym_err is not None else 0.8
        delta = abs(repaired - original) / max(max(repaired, original), EPS)
        c_delta = 1.0 - min(delta, 1.0)
        c_scale = 1.0 - min(abs(scale - 1.0) / max(MAX_SCALE, 1e-9), 1.0) * 0.3
        c_router = 1.0 - min(router_err, 1.0) * 0.5
        # Blend: symmetry most important, then small change, then router consistency, then link hint
        conf = 0.45 * c_sym + 0.25 * c_delta + 0.2 * c_router + 0.1 * max(link_conf_hint, 0.7)
        return max(0.0, min(1.0, conf))

    # Status confidence
    def status_confidence(i: str) -> float:
        j = peer_of.get(i)
        evid = 0
        if st[i] == ("up" if active(rx[i], tx[i]) else "down"):
            evid += 1
        if st[i] == orig_st.get(i):
            evid += 1
        if not active(rx[i], tx[i]) and st[i] == "down":
            evid += 1
        if j and j in st and st[i] == st[j]:
            evid += 1
        return min(1.0, 0.6 + 0.1 * evid)

    # Build result
    result: Dict[str, Dict[str, Tuple]] = {}
    for i, d in telemetry.items():
        r = rid_of.get(i)
        rerr = router_pre_err.get(r, 0.0)

        s_err_rx = sym_err_for_rx(i)
        s_err_tx = sym_err_for_tx(i)

        rx_conf = field_conf(i, rx[i], orig_rx[i], s_err_rx, scale_rx_by_iface.get(i, 1.0),
                             rerr, link_conf_rx.get(i, 0.85))
        tx_conf = field_conf(i, tx[i], orig_tx[i], s_err_tx, scale_tx_by_iface.get(i, 1.0),
                             rerr, link_conf_tx.get(i, 0.85))
        s_conf = status_confidence(i)

        # If final status is down, overwrite rates to zero confidently
        if st[i] == "down":
            rx[i] = 0.0
            tx[i] = 0.0
            rx_conf = 1.0 if orig_rx[i] <= EPS else min(rx_conf, 0.85)
            tx_conf = 1.0 if orig_tx[i] <= EPS else min(tx_conf, 0.85)

        out = {}
        out["rx_rate"] = (orig_rx[i], rx[i], round(rx_conf, 3))
        out["tx_rate"] = (orig_tx[i], tx[i], round(tx_conf, 3))
        out["interface_status"] = (orig_st[i], st[i], round(s_conf, 3))
        # Copy metadata unchanged
        out["connected_to"] = d.get("connected_to")
        out["local_router"] = d.get("local_router")
        out["remote_router"] = d.get("remote_router")
        result[i] = out

    return result

# EVOLVE-BLOCK-END


def run_repair(telemetry: Dict[str, Dict[str, Any]], topology: Dict[str, List[str]]) -> Dict[str, Any]:
    """
    Main entry point used by the evaluator.
    """
    return repair_network_telemetry(telemetry, topology)