"""
08_download_phase_picks.py
Downloads P and S phase picks from the ISC Bulletin for each catalog event.

The ISC (International Seismological Centre) aggregates picks from multiple agencies,
including the Ecuadorian IG-EPN network. Picks are cross-matched with the stations
available in data/waveforms/signal/.

Output: data/catalog/phase_picks.json
  {
    "20160416_235836": {
      "EC.ANTS": {"P_sec": 11.2, "P_stream": 71.2, "S_sec": 18.4, "S_stream": 78.4},
      "EC.BANO": {"P_sec": 14.8, "P_stream": 74.8},
      ...
    },
    ...
  }
  - P_sec    : P travel time in seconds from earthquake origin
  - P_stream : P position in MiniSEED stream (= PRE_ORIGIN_SEC + P_sec)
  - S_sec / S_stream : same but for S wave

Resumable script: if interrupted, re-running skips already-downloaded events.

Usage:
  PYTHONUTF8=1 python 08_download_phase_picks.py               # all events
  PYTHONUTF8=1 python 08_download_phase_picks.py --max 20      # test with 20
  PYTHONUTF8=1 python 08_download_phase_picks.py --delay 1.0   # slower if rate-limited
"""

import argparse
import json
import time
from pathlib import Path

from obspy import read_events
from obspy.clients.fdsn import Client

import config

# ─── Recognized P and S phases ───────────────────────────────────────────────
P_PHASES = {"P", "Pg", "Pb", "Pn", "Pdif", "Pdiff", "Pn", "PKPdf", "PKP"}
S_PHASES = {"S", "Sg", "Sb", "Sn", "SKS"}

PRE_SEC    = config.PRE_ORIGIN_SEC          # 60 s before origin in the stream
PICKS_PATH = Path("data/catalog/phase_picks.json")
SIGNAL_DIR = Path("data/waveforms/signal")


# ─── Helpers ──────────────────────────────────────────────────────────────────
def available_stations(event_dir: Path) -> set:
    """Returns {'NET.STA', ...} for the MiniSEED files in the event folder."""
    stas = set()
    for f in event_dir.glob("*.mseed"):
        parts = f.stem.split(".")
        if len(parts) >= 2:
            stas.add(f"{parts[0]}.{parts[1]}")
    return stas


def extract_picks(isc_event, t_origin, available: set) -> dict:
    """
    Extracts P and S picks from the ISC event for stations we have.
    Returns {NET.STA: {P_sec, P_stream, S_sec, S_stream}}.
    Only saves the first P pick and first S pick per station.
    """
    picks_by_id = {str(p.resource_id): p for p in isc_event.picks}

    # Use the origin with the most arrivals (ISC may have multiple origins)
    origin = max(isc_event.origins,
                 key=lambda o: len(o.arrivals),
                 default=isc_event.origins[0])

    result = {}
    for arr in origin.arrivals:
        phase = arr.phase or ""
        if phase not in P_PHASES and phase not in S_PHASES:
            continue

        pick = picks_by_id.get(str(arr.pick_id))
        if pick is None:
            continue

        wid = pick.waveform_id
        net = (wid.network_code or "").strip()
        sta = (wid.station_code or "").strip()
        if not sta:
            continue

        key_full = f"{net}.{sta}" if net else sta

        # Find exact match or by station code only
        matched = None
        if key_full in available:
            matched = key_full
        else:
            for av in available:
                if av.split(".")[-1] == sta:
                    matched = av
                    break
        if matched is None:
            continue

        try:
            offset = float(pick.time - t_origin)
        except Exception:
            continue

        if offset < 0 or offset > 600:
            continue

        entry = result.setdefault(matched, {})

        if phase in P_PHASES and "P_sec" not in entry:
            entry["P_sec"]    = round(offset, 3)
            entry["P_stream"] = round(PRE_SEC + offset, 3)

        elif phase in S_PHASES and "S_sec" not in entry:
            entry["S_sec"]    = round(offset, 3)
            entry["S_stream"] = round(PRE_SEC + offset, 3)

    return result


def save(db: dict):
    PICKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PICKS_PATH, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Download P/S picks from ISC for the Ecuador catalog")
    parser.add_argument("--max",   type=int,   default=None,
                        help="Maximum events to process (default: all)")
    parser.add_argument("--delay", type=float, default=0.6,
                        help="Pause between requests (seconds, default=0.6)")
    args = parser.parse_args()

    print("=" * 60)
    print("P/S Picks — ISC Bulletin (International Seismological Centre)")
    print("=" * 60)

    # Local catalog
    print(f"Loading catalog: {config.CATALOG_PATH}")
    cat = read_events(config.CATALOG_PATH)
    print(f"  {len(cat)} events")

    # Cache of already-downloaded picks (resumable)
    picks_db: dict = {}
    if PICKS_PATH.exists():
        with open(PICKS_PATH, "r", encoding="utf-8") as f:
            picks_db = json.load(f)
        print(f"  {len(picks_db)} events already cached — will be skipped")

    isc = Client("ISC")

    eventos = list(cat)
    if args.max:
        eventos = eventos[:args.max]

    n_ok = n_skip = n_err = n_nofolder = 0

    for i, ev in enumerate(eventos):
        try:
            origin = ev.preferred_origin() or ev.origins[0]
            t0     = origin.time
            mag    = (ev.preferred_magnitude() or ev.magnitudes[0]).mag
        except Exception:
            n_err += 1
            continue

        folder = t0.strftime("%Y%m%d_%H%M%S")

        # Already downloaded
        if folder in picks_db:
            n_skip += 1
            continue

        event_dir = SIGNAL_DIR / folder
        if not event_dir.exists():
            picks_db[folder] = {}
            n_nofolder += 1
            continue

        available = available_stations(event_dir)
        if not available:
            picks_db[folder] = {}
            continue

        # Query ISC
        try:
            isc_cat = isc.get_events(
                starttime       = t0 - 30,
                endtime         = t0 + 30,
                latitude        = origin.latitude,
                longitude       = origin.longitude,
                maxradius       = 1.5,
                minmagnitude    = max(2.5, mag - 0.8),
                includearrivals = True,
            )
        except Exception as e:
            print(f"  [{i+1:3d}/{len(eventos)}] {folder}  ISC ERROR: {e}")
            picks_db[folder] = {}
            n_err += 1
            time.sleep(args.delay)
            continue

        if not isc_cat:
            print(f"  [{i+1:3d}/{len(eventos)}] {folder}  no match in ISC")
            picks_db[folder] = {}
            time.sleep(args.delay)
            continue

        # Closest ISC event in time
        best      = min(isc_cat,
                        key=lambda e: abs(float(
                            (e.preferred_origin() or e.origins[0]).time - t0)))
        t_best    = (best.preferred_origin() or best.origins[0]).time
        delta_t   = abs(float(t_best - t0))

        sta_picks = extract_picks(best, t_best, available)
        picks_db[folder] = sta_picks

        n_P = sum(1 for v in sta_picks.values() if "P_sec" in v)
        n_S = sum(1 for v in sta_picks.values() if "S_sec" in v)
        print(f"  [{i+1:3d}/{len(eventos)}] {folder}  M{mag:.1f}  "
              f"Δt={delta_t:.1f}s  stas={len(sta_picks)}  P={n_P}  S={n_S}")
        n_ok += 1

        # Save every 10 events
        if (i + 1) % 10 == 0:
            save(picks_db)
            print(f"    → partial save ({len(picks_db)} events)")

        time.sleep(args.delay)

    save(picks_db)

    print(f"\n{'='*60}")
    print(f"Summary: {n_ok} with picks | {n_skip} cached | "
          f"{n_err} errors | {n_nofolder} no waveform folder")
    print(f"Picks saved to: {PICKS_PATH}")

    # Statistics
    total_P = sum(1 for ev in picks_db.values()
                  for v in ev.values() if "P_sec" in v)
    total_S = sum(1 for ev in picks_db.values()
                  for v in ev.values() if "S_sec" in v)
    con_picks = sum(1 for ev in picks_db.values() if ev)
    print(f"\nStatistics:")
    print(f"  Events with picks : {con_picks} / {len(picks_db)}")
    print(f"  Total P picks     : {total_P}")
    print(f"  Total S picks     : {total_S}")


if __name__ == "__main__":
    main()
