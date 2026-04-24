"""
08_download_phase_picks.py
Descarga picks de fases P y S del ISC Bulletin para cada evento del catálogo.

El ISC (International Seismological Centre) agrega picks de múltiples agencias,
incluyendo la red ecuatoriana IG-EPN. Los picks se cruzan con las estaciones
disponibles en data/waveforms/signal/.

Salida: data/catalog/phase_picks.json
  {
    "20160416_235836": {
      "EC.ANTS": {"P_sec": 11.2, "P_stream": 71.2, "S_sec": 18.4, "S_stream": 78.4},
      "EC.BANO": {"P_sec": 14.8, "P_stream": 74.8},
      ...
    },
    ...
  }
  - P_sec    : segundos de tiempo de viaje P desde el origen del sismo
  - P_stream : posición de P en el stream MiniSEED (= PRE_ORIGIN_SEC + P_sec)
  - S_sec / S_stream : igual pero para onda S

Script reanudable: si se interrumpe, al re-ejecutar salta los eventos ya descargados.

Uso:
  PYTHONUTF8=1 python 08_download_phase_picks.py               # todos los eventos
  PYTHONUTF8=1 python 08_download_phase_picks.py --max 20      # prueba con 20
  PYTHONUTF8=1 python 08_download_phase_picks.py --delay 1.0   # más lento si hay rate-limit
"""

import argparse
import json
import time
from pathlib import Path

from obspy import read_events
from obspy.clients.fdsn import Client

import config

# ─── Fases P y S reconocidas ─────────────────────────────────────────────────
P_PHASES = {"P", "Pg", "Pb", "Pn", "Pdif", "Pdiff", "Pn", "PKPdf", "PKP"}
S_PHASES = {"S", "Sg", "Sb", "Sn", "SKS"}

PRE_SEC    = config.PRE_ORIGIN_SEC          # 60 s antes del origen en el stream
PICKS_PATH = Path("data/catalog/phase_picks.json")
SIGNAL_DIR = Path("data/waveforms/signal")


# ─── Helpers ──────────────────────────────────────────────────────────────────
def estaciones_disponibles(event_dir: Path) -> set:
    """Devuelve {'NET.STA', ...} para los MiniSEED de la carpeta del evento."""
    stas = set()
    for f in event_dir.glob("*.mseed"):
        parts = f.stem.split(".")
        if len(parts) >= 2:
            stas.add(f"{parts[0]}.{parts[1]}")
    return stas


def extraer_picks(isc_event, t_origin, available: set) -> dict:
    """
    Extrae picks P y S del evento ISC para las estaciones que tenemos.
    Retorna {NET.STA: {P_sec, P_stream, S_sec, S_stream}}.
    Solo guarda el primer pick P y el primer pick S por estación.
    """
    picks_by_id = {str(p.resource_id): p for p in isc_event.picks}

    # Usar el origin con más arrivals (ISC puede tener varios origins)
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

        # Buscar coincidencia exacta o solo por STA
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


def guardar(db: dict):
    PICKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PICKS_PATH, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Descarga picks P/S del ISC para el catálogo de Ecuador")
    parser.add_argument("--max",   type=int,   default=None,
                        help="Máximo de eventos a procesar (por defecto: todos)")
    parser.add_argument("--delay", type=float, default=0.6,
                        help="Pausa entre requests (segundos, default=0.6)")
    args = parser.parse_args()

    print("=" * 60)
    print("Picks P/S — ISC Bulletin (International Seismological Centre)")
    print("=" * 60)

    # Catálogo local
    print(f"Cargando catálogo: {config.CATALOG_PATH}")
    cat = read_events(config.CATALOG_PATH)
    print(f"  {len(cat)} eventos")

    # Caché de picks ya descargados (reanudable)
    picks_db: dict = {}
    if PICKS_PATH.exists():
        with open(PICKS_PATH, "r", encoding="utf-8") as f:
            picks_db = json.load(f)
        print(f"  {len(picks_db)} eventos ya en caché — se saltarán")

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

        # Ya descargado
        if folder in picks_db:
            n_skip += 1
            continue

        event_dir = SIGNAL_DIR / folder
        if not event_dir.exists():
            picks_db[folder] = {}
            n_nofolder += 1
            continue

        available = estaciones_disponibles(event_dir)
        if not available:
            picks_db[folder] = {}
            continue

        # Consultar ISC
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
            print(f"  [{i+1:3d}/{len(eventos)}] {folder}  ERROR ISC: {e}")
            picks_db[folder] = {}
            n_err += 1
            time.sleep(args.delay)
            continue

        if not isc_cat:
            print(f"  [{i+1:3d}/{len(eventos)}] {folder}  sin coincidencia en ISC")
            picks_db[folder] = {}
            time.sleep(args.delay)
            continue

        # Evento ISC más cercano en tiempo
        best      = min(isc_cat,
                        key=lambda e: abs(float(
                            (e.preferred_origin() or e.origins[0]).time - t0)))
        t_best    = (best.preferred_origin() or best.origins[0]).time
        delta_t   = abs(float(t_best - t0))

        sta_picks = extraer_picks(best, t_best, available)
        picks_db[folder] = sta_picks

        n_P = sum(1 for v in sta_picks.values() if "P_sec" in v)
        n_S = sum(1 for v in sta_picks.values() if "S_sec" in v)
        print(f"  [{i+1:3d}/{len(eventos)}] {folder}  M{mag:.1f}  "
              f"Δt={delta_t:.1f}s  stas={len(sta_picks)}  P={n_P}  S={n_S}")
        n_ok += 1

        # Guardar cada 10 eventos
        if (i + 1) % 10 == 0:
            guardar(picks_db)
            print(f"    → guardado parcial ({len(picks_db)} eventos)")

        time.sleep(args.delay)

    guardar(picks_db)

    print(f"\n{'='*60}")
    print(f"Resumen: {n_ok} con picks | {n_skip} en caché | "
          f"{n_err} errores | {n_nofolder} sin carpeta waveform")
    print(f"Picks guardados en: {PICKS_PATH}")

    # Estadísticas
    total_P = sum(1 for ev in picks_db.values()
                  for v in ev.values() if "P_sec" in v)
    total_S = sum(1 for ev in picks_db.values()
                  for v in ev.values() if "S_sec" in v)
    con_picks = sum(1 for ev in picks_db.values() if ev)
    print(f"\nEstadísticas:")
    print(f"  Eventos con picks   : {con_picks} / {len(picks_db)}")
    print(f"  Total picks P       : {total_P}")
    print(f"  Total picks S       : {total_S}")


if __name__ == "__main__":
    main()
