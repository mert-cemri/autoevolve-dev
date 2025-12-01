"""
Network interface telemetry repair with robust link hardening and safe router balancing.

Core ideas (Hodor-inspired):
- Signal collection: use both ends of each link (my_tx≈peer_rx, my_rx≈peer_tx)
- Signal hardening: robustly enforce link symmetry (2% tolerance), preferring the
  larger reading when there's strong asymmetry (to avoid averaging a good value
  with a corrupted near-zero)
- Dynamic checks: any 'down' on a link zeros both ends (no traffic on a down link)
- Safe flow conservation: only balance routers on orphan interfaces (no visible peer),
  leaving hardened link pairs untouched

Confidence reflects redundancy agreement and change magnitude; we avoid overconfidence.
"""
# EVOLVE-BLOCK-START
from typing import Dict, Any, Tuple, List
from collections import defaultdict

def repair_network_telemetry(telemetry: Dict[str, Dict[str, Any]],
                             topology: Dict[str, List[str]]) -> Dict[str, Dict[str, Tuple]]:
    tau = 0.02             # hardening tolerance (~2%)
    small_abs = 0.05       # Mbps considered "near-zero"
    big_ratio = 3.0        # strong asymmetry threshold
    zero_thr = 1e-9

    def clamp(x: float, lo: float, hi: float) -> float:
        return lo if x < lo else hi if x > hi else x

    def f32(x: Any) -> float:
        try:
            return float(x)
        except Exception:
            return 0.0

    # Build peer map
    peers: Dict[str, str] = {}
    for iid, d in telemetry.items():
        p = d.get("connected_to")
        if isinstance(p, str):
            peers[iid] = p

    # Working state
    work = {}
    for iid, d in telemetry.items():
        st = str(d.get("interface_status", "unknown")).lower()
        rx_o = f32(d.get("rx_rate", 0.0))
        tx_o = f32(d.get("tx_rate", 0.0))
        rx = max(0.0, rx_o)
        tx = max(0.0, tx_o)
        c_rx = c_tx = None
        if st != "up":
            rx = tx = 0.0
            c_rx = c_tx = 0.98
        work[iid] = {"st": st, "orig_rx": rx_o, "orig_tx": tx_o, "rx": rx, "tx": tx, "c_rx": c_rx, "c_tx": c_tx}

    # If either end is down, zero both ends with high confidence
    seen = set()
    for a in telemetry.keys():
        b = peers.get(a)
        if not b or b not in telemetry:
            continue
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        wa, wb = work[a], work[b]
        if wa["st"] != "up" or wb["st"] != "up":
            for w in (wa, wb):
                w["rx"] = 0.0
                w["tx"] = 0.0
                w["c_rx"] = 0.98
                w["c_tx"] = 0.98

    # Confidence from redundancy and move magnitude
    def conf_from_pair(a_val: float, b_val: float, new_val: float, orig_val: float) -> float:
        denom = max(abs(a_val), abs(b_val), 1.0)
        agree = 1.0 - abs(a_val - b_val) / denom
        base = clamp(agree, 0.05, 0.99)
        denom2 = max(abs(new_val), abs(orig_val), 1.0)
        move = abs(new_val - orig_val) / denom2
        return clamp(0.7 * base + 0.3 * (1.0 - move), 0.05, 0.99)

    # Robust hardening for a direction (x from A, y from B)
    def harden(x: float, y: float, orig_x: float, orig_y: float) -> Tuple[float, float, float, bool]:
        denom = max(abs(x), abs(y), 1.0)
        rel = abs(x - y) / denom
        if rel <= tau:
            # Good agreement: nudge confidences high
            c = clamp(1.0 - rel * 2.0, 0.9, 0.99)
            return x, y, c, False  # values unchanged, confidence suggestion, unchanged flag
        # Strong asymmetry: pick the larger (assume small value is faulty)
        ax, ay = abs(x), abs(y)
        mn, mx = (ax, ay) if ax <= ay else (ay, ax)
        ratio = mx / max(mn, small_abs)
        if mn <= small_abs and mx > small_abs or ratio >= big_ratio:
            h = max(x, y, key=abs)
        else:
            # Moderate disagreement: average
            h = 0.5 * (x + y)
        # Return hardened value applied to both sides; confidence derived per side later
        return h, h, None, True

    # Link symmetry hardening (process every link once)
    seen.clear()
    for a in telemetry.keys():
        b = peers.get(a)
        if not b or b not in telemetry:
            continue
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        wa, wb = work[a], work[b]

        # a.tx ≈ b.rx
        x, y = wa["tx"], wb["rx"]
        hx, hy, c_suggest, changed = harden(x, y, wa["orig_tx"], wb["orig_rx"])
        if changed:
            wa["tx"] = max(0.0, hx)
            wb["rx"] = max(0.0, hy)
            wa["c_tx"] = conf_from_pair(x, y, hx, wa["orig_tx"])
            wb["c_rx"] = conf_from_pair(x, y, hy, wb["orig_rx"])
        else:
            if wa["c_tx"] is None:
                wa["c_tx"] = c_suggest
            if wb["c_rx"] is None:
                wb["c_rx"] = c_suggest

        # a.rx ≈ b.tx
        x, y = wa["rx"], wb["tx"]
        hx, hy, c_suggest, changed = harden(x, y, wa["orig_rx"], wb["orig_tx"])
        if changed:
            wa["rx"] = max(0.0, hx)
            wb["tx"] = max(0.0, hy)
            wa["c_rx"] = conf_from_pair(x, y, hx, wa["orig_rx"])
            wb["c_tx"] = conf_from_pair(x, y, hy, wb["orig_tx"])
        else:
            if wa["c_rx"] is None:
                wa["c_rx"] = c_suggest
            if wb["c_tx"] is None:
                wb["c_tx"] = c_suggest

    # Safe router-level flow conservation: adjust only orphans (no peer present)
    router_ifaces = defaultdict(list)
    # Use provided topology; if missing membership, augment from telemetry metadata
    for r, ifs in topology.items():
        for iid in ifs:
            if iid in telemetry:
                router_ifaces[str(r)].append(iid)
    for iid, d in telemetry.items():
        lr = d.get("local_router")
        if lr is not None:
            if iid not in router_ifaces[str(lr)]:
                router_ifaces[str(lr)].append(iid)

    for r, ifs in router_ifaces.items():
        rifs = [i for i in ifs if i in work and work[i]["st"] == "up"]
        if not rifs:
            continue
        sum_in = sum(work[i]["rx"] for i in rifs)
        sum_out = sum(work[i]["tx"] for i in rifs)
        max_sum = max(sum_in, sum_out, 1.0)
        if abs(sum_in - sum_out) / max_sum <= tau:
            continue

        # Orphans: interfaces whose peer is missing (cannot link-harden)
        orphans = [i for i in rifs if peers.get(i) not in telemetry]
        if not orphans:
            continue

        delta = sum_in - sum_out  # >0 too much in; <0 too much out
        # Decide which side to adjust on orphans: pick side with lower average confidence
        avg_c_rx = sum((work[i]["c_rx"] if work[i]["c_rx"] is not None else 0.75) for i in orphans) / len(orphans)
        avg_c_tx = sum((work[i]["c_tx"] if work[i]["c_tx"] is not None else 0.75) for i in orphans) / len(orphans)
        target_side = "tx" if avg_c_tx <= avg_c_rx else "rx"

        need = abs(delta)
        weights = [work[i][target_side] for i in orphans]
        total_w = sum(weights)
        if total_w <= zero_thr:
            weights = [1.0] * len(orphans)
            total_w = float(len(orphans))

        for idx, i in enumerate(orphans):
            share = weights[idx] / total_w
            change = share * need
            if delta > 0:
                # too much in; increase tx or decrease rx on orphans
                if target_side == "tx":
                    old = work[i]["tx"]; new = old + change
                    work[i]["tx"] = new
                    relc = change / max(old, 1.0)
                    work[i]["c_tx"] = clamp((work[i]["c_tx"] or 0.75) * (1.0 - 0.5 * min(relc, 1.0)), 0.2, 0.95)
                else:
                    old = work[i]["rx"]; new = max(0.0, old - change)
                    work[i]["rx"] = new
                    relc = change / max(old, 1.0)
                    work[i]["c_rx"] = clamp((work[i]["c_rx"] or 0.75) * (1.0 - 0.5 * min(relc, 1.0)), 0.2, 0.95)
            else:
                # too much out; increase rx or decrease tx on orphans
                if target_side == "rx":
                    old = work[i]["rx"]; new = old + change
                    work[i]["rx"] = new
                    relc = change / max(old, 1.0)
                    work[i]["c_rx"] = clamp((work[i]["c_rx"] or 0.75) * (1.0 - 0.5 * min(relc, 1.0)), 0.2, 0.95)
                else:
                    old = work[i]["tx"]; new = max(0.0, old - change)
                    work[i]["tx"] = new
                    relc = change / max(old, 1.0)
                    work[i]["c_tx"] = clamp((work[i]["c_tx"] or 0.75) * (1.0 - 0.5 * min(relc, 1.0)), 0.2, 0.95)

    # Finalize output
    result: Dict[str, Dict[str, Tuple]] = {}
    for iid, d in telemetry.items():
        w = work[iid]
        rx_rep = max(0.0, w["rx"])
        tx_rep = max(0.0, w["tx"])
        c_rx = w["c_rx"] if w["c_rx"] is not None else (0.9 if abs(rx_rep - w["orig_rx"]) <= max(1.0, abs(w["orig_rx"])) * tau else 0.7)
        c_tx = w["c_tx"] if w["c_tx"] is not None else (0.9 if abs(tx_rep - w["orig_tx"]) <= max(1.0, abs(w["orig_tx"])) * tau else 0.7)
        result[iid] = {
            "rx_rate": (w["orig_rx"], rx_rep, float(clamp(c_rx, 0.0, 1.0))),
            "tx_rate": (w["orig_tx"], tx_rep, float(clamp(c_tx, 0.0, 1.0))),
            # Preserve reported status; counters ensure feasibility; high confidence
            "interface_status": (d.get("interface_status", "unknown"), d.get("interface_status", "unknown"), 0.95),
            # Copy metadata unchanged
            "connected_to": d.get("connected_to"),
            "local_router": d.get("local_router"),
            "remote_router": d.get("remote_router"),
        }
    return result
# EVOLVE-BLOCK-END


def run_repair(telemetry: Dict[str, Dict[str, Any]], topology: Dict[str, List[str]]) -> Dict[str, Any]:
    """
    Main entry point called by the evaluator.
    """
    return repair_network_telemetry(telemetry, topology)