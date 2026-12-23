# Global ionosphere maps at every station: anchor first, timing check second

Date: 2026-12-23. Owner: mjh. Ledger item: `gim-for-hf-delay` (hamsci-ops).

## Why

With sigmond v3.100.1 (planned for after v3.100's approval; hf-timestd main already
carries the change), every hf-timestd station downloads the IGS global ionosphere maps
(GIMs, IONEX files) from the fleet mirror on wd30, with no Earthdata login of its own.
This design assumes that release has shipped. Nothing on a station reads those maps in real time. Michael wants them to
improve the physics at stations that have no GNSS receiver of their own. Two
calculations stand to gain:

1. **The carrier-phase TEC product** (hamsci-physics `physics_fusion_service`).
   Carrier phase measures only changes in TEC. The service takes the absolute level
   from the station's own GNSS VTEC. Without a GNSS receiver it falls back to TEC from
   the HF group-delay fit, which its own comment calls "rarely usable", or publishes
   the series without an absolute level. A map gives that level at any point on Earth.
2. **The HF timing delay** (hamsci-dsp `propagation/model.py`, used by hf-timestd).
   The delay comes from an electron-density profile built from WAM-IPE and GIRO.
   Nobody yet knows how far those profiles stray from measured TEC, path by path.

Michael chose to do both in two steps. **Step A** (this design, to build now) makes
the map the absolute level for carrier-phase TEC wherever no calibrated GNSS VTEC
exists, and logs the profile's TEC beside the map's TEC for every timing path, with
no change to any delay. **Step B** (outlined below, not to build yet) lets the map
correct the profile, and waits until Step A's log shows the size of the error.

## What we found (2026-12-23)

- **hamsci-dsp `ionosphere/model.py`.** `IonosphericDelayCalculator._estimate_vertical_tec`
  ranks IRI-2020 above IONEX. iri2020 imports on B4 and KPH2, so the maps never
  answer. `_find_ionex_file` wants a file for the exact UTC day. IGS Rapid maps arrive
  a day or more late, so in real time it finds none.
- **hamsci-dsp `propagation/transmission_time.py`.** Builds `IonosphericModel` with no
  `ionex_dir`, so the maps cannot reach that path at all.
- **hamsci-dsp `propagation/model.py`, `HFPropagationModel`.** Integrates the group
  delay through the IonoDataService profile (`_integrate_group_delay`). It falls back
  to `40.3·TEC/(c·f²)` only without a profile.
- **hamsci-dsp `ionosphere/ionex.py`, `IONEXParser`.** Three faults:
  - It hard-codes 0.1 TECU per count, where it should read the `EXPONENT` record.
  - It keeps the 9999 "no value" cells as data.
  - It clamps a time outside the file's span to the first or last map without saying so.
  - Separately, it interpolates between maps in an Earth-fixed frame, so the daytime
    bulge smears between maps 1–2 h apart.
- **CDDIS** (listed 2026-12-23 from wd30):
  - CODE publishes hourly maps: a forecast for today (`COD0OPSP0D_…_01D_01H_GIM`), a
    forecast for tomorrow (`COD0OPSP1D_…`) and a Rapid map (`COD0OPSRAP_…`, about one
    day late).
  - IGS Rapid (`IGS0OPSRAP_…_02H`) arrives about one day late, and IGS Final about two
    weeks late.
  - On day 357, the folder already held P0D for 357 and P1D for 358.
  - CODE issues P0D (today) and P1D (tomorrow) together once a day, at about 07:23 UTC;
    COD RAP for yesterday at about 07:06 UTC (from the `PGM / RUN BY / DATE` headers of
    2026-12-23). Each holds 25 hourly maps, 00:00 to 24:00, `EXPONENT -1`.
  - So before about 07:30 UTC plus the fetch delay, the newest map for today comes from
    yesterday's P1D, issued up to about 41 h before.
- **hamsci-physics `physics_fusion_service.py`, lines ~1360–1445.**
  - The anchor order runs GNSS, then GROUP_DELAY, then NONE.
  - `anchor_status` takes the values `ANCHORED_GNSS`, `ANCHORED_GROUP_DELAY` and so on.
  - The anchor source gets chosen once per minute for every station
    (`anchor_source`); a per-path anchor needs that loop restructured, not just a new
    branch.
  - The dTEC record carries `anchor_tec_tecu`, `is_anchored` and `anchor_status`, and
    no uncertainty.
  - `STATION_COORDS` (line ~1046) sits inside `_build_ipp_measurements`, holds WWV,
    WWVH and BPM only (no CHU), and nothing else can call it.
  - `self.ionex_dir` already names the service's own output folder for HF-derived
    maps (`data_root/phase2/ionex`, `hftd_*.ionex`).
  - The product schemas live in hamsci-dsp (`schemas/l3_dtec_v1.json`, `registry.json`).
- **Timing processes** (hf-timestd): `HFPropagationModel` gets built in at least four
  places (ArrivalPatternMatrix inside every `timestd-metrology@` instance and fusion,
  metrology's fallback, fusion's physics model, `PropagationModeSolver`). It calls the
  library's `IonoDataService.get_instance()`, not hf-timestd's shim. `_evaluate_mode`
  integrates the profile once per mode at the first reflection point (1/(2n) of the
  path), not at the midpoint.
- **Station timer:** `timestd-ionex-download.timer` runs `OnCalendar=03:00` with
  `RandomizedDelaySec=1800`.
  - `_read_gnss_vtec` reads L3 `gnss_vtec` and takes no account of the new
    `dcb_corrected` flag.

## Goals

- At a station without GNSS, carrier-phase TEC carries an absolute level from a map,
  labelled as such. Its uncertainty reflects which map and how old it was.
- At a station with GNSS, a calibrated local VTEC keeps first place, and a map fills
  in while the receiver bias has not yet settled (`dcb_corrected = false`).
- For every timing path, the station records the profile's vertical TEC at the
  path midpoint beside the map's TEC there, with the map's kind and age. That record
  lasts long enough to judge Step B from a week of data at several stations.
- Every map value a station uses comes from a file whose maps cover that moment. The
  code never stretches a map to a time outside its file.

## Non-goals

- No change to any computed delay, to the mode solver, or to any timing output in Step A.
- No change to the order IRI-2020 → IONEX in `IonosphericDelayCalculator` (the
  `40.3·TEC/(c·f²)` fallback). That formula fits a wave that passes through the
  ionosphere, and a skywave turns back inside it, so feeding it a map would make a
  wrong number look measured. Approach C, dropped.
- No real-time GNSS (NTRIP/SSR) maps.

## Anti-goals: failures even if the code runs

- Labelling a forecast map's value as a measurement. Every value carries the map's
  kind (`final`, `rapid`, `forecast`) and its age.
- Letting the map override a calibrated local GNSS VTEC.
- Making the mirror or the lookup a new way for a station to stall at start-up or
  fill its disk.
- Writing a log too sparse or short-lived to decide Step B.

## Approaches considered

- **A. Map as anchor, and as a check on timing.** Chosen for now. Low risk; nothing
  that times the stations moves; the log answers whether B is worth doing.
- **B. A, plus the map scales the F2 peak of the timing profile.** Chosen as the
  second step, built only after A's log shows how far the profiles miss.
- **C. The map's TEC feeds the existing `40.3·TEC/(c·f²)` fallback, above IRI.**
  Dropped: wrong physics for a skywave (see Non-goals).

## Design, Step A

### 1. The mirror carries CODE's hourly maps (wsprdaemon-server `sigmondb/ionex_mirror.py`)

- Add the products `COD0OPSRAP`, `COD0OPSP0D` and `COD0OPSP1D`, all
  `…_01D_01H_GIM.INX.gz`, beside the IGS `FIN` and `RAP` (`…_01D_02H_…`).
- The forecasts live in the same CDDIS folder `products/ionex/YYYY/DDD/`, under the
  day they forecast. So the fetch also asks for today and tomorrow, not only past days.
- **Replacing forecasts.** CODE may re-issue a forecast file. The mirror fetches P0D
  and P1D again on every run while their day remains today or tomorrow. A past day's
  forecast never changes, so the mirror stops fetching it once the day has passed.
  Prune as now (60 days).
- Extend the filename pattern `_NAME`, which governs pruning, to the new names.
- Move the mirror timer to every three hours, with one run at 07:50 UTC (for example
  `01/3:50`), so the 07:23 forecasts reach the mirror within about half an hour.

### 2. Stations download the newest maps (hf-timestd `scripts/ionex_integration.py`, daily script)

- Each run fetches, from the mirror:
  - today's P0D and tomorrow's P1D;
  - the best available map for each of the last three days, in the order IGS FIN,
    IGS RAP, COD RAP.
- Keep the 30-day clean-up. These files run about 150–400 KB each, so 30 days stay
  under about 40 MB.
- The station timer runs daily (`OnCalendar=03:00`, `RandomizedDelaySec=1800`), which
  would leave a station on yesterday's P1D until the next morning. Run it every three
  hours, one run soon after 08:00 UTC, keeping a randomized delay of up to 30 min so
  the fleet does not hit wd30 at once (exact times: builder's call). The unit's
  `Type=oneshot` and timeouts stay as they are.
- **Keep the old lookup as it is.** `IonosphericModel._find_ionex_file` must match
  only IGS FIN and RAP names, so today's COD forecast in the same folder cannot reach
  the old IONEX tier or `tec_validator`. That keeps the promise that no delay changes,
  even on a host where iri2020 fails to import.

### 3. One lookup, honest about its source (hamsci-dsp, new `ionosphere/gim.py`)

```
GimValue = (vtec_tecu: float, sigma_tecu: float, product: str, kind: str,
            map_epoch: datetime, age_h: float, file: Path)

class GimStore:
    def __init__(self, ionex_dir: Path, max_age_h: float = 48.0): ...
    def vtec(self, lat: float, lon: float, t: datetime) -> Optional[GimValue]
```

- **Choosing a file:** among the files in `ionex_dir` whose maps cover `t`, rank them
  IGS FIN, IGS RAP, COD RAP, COD P0D, COD P1D, and take the first that yields a value.
  A file covers `t` when its first map epoch ≤ t ≤ its last. Never clamp.
- **Interpolation:** in time, between the two maps either side of `t`, rotating each
  map about the pole by the hour difference before blending. The IONEX 1.0 document
  recommends this ("rotated maps"); it keeps the daytime bulge in place relative to the
  Sun. In space, bilinear, as now.
- **Parser fixes** (`ionex.py`):
  - Read `EXPONENT`, and mask 9999.
  - Expose the file's map epochs and its header `INTERVAL`, so the store can test
    coverage.
- **`age_h`:** for a forecast, hours from the file's issue time (the `PGM / RUN BY /
  DATE` header record) to `t`; for a Final or Rapid map, `None` (measured after the
  fact, so age means nothing). The store refuses a forecast issued more than
  `max_age_h` (48 h) before `t`. Yesterday's P1D runs up to about 41 h old before
  today's P0D arrives, so 48 h leaves no daily gap while refusing anything older.
- **`sigma_tecu`:** a fixed table by kind, documented as rough:
  - final 2, rapid 3, forecast 5;
  - plus 0.1 TECU per hour of `age_h` for a forecast (so yesterday's P1D at 41 h
    reads about 9).
  These start the uncertainty honestly. The Step A log refines them.
- **Cache:** parse each file once, keyed by path and mtime; keep at most 8 files
  parsed. A file that fails to parse gets logged once per path and mtime, then skipped.
- **No network:** the store reads only `ionex_dir`.
- **No default folder in the library:** the caller passes the folder. Only the
  physics fusion service (section 4 and 5) constructs a `GimStore` in Step A.

### 4. Carrier-phase TEC takes its level from the map (hamsci-physics `physics_fusion_service.py`)

- **Transmitter coordinates:** lift `STATION_COORDS` out of `_build_ipp_measurements`
  into one module-level table both use, and add CHU (45.2950 N, 75.7533 W).
- **Restructure the anchor choice** from one source per minute to one per
  station-channel: `anchor_source` becomes per record.
- **The new anchor order, per station-channel and minute:**
  1. Local GNSS VTEC, only if its row says `dcb_corrected` true (read the flag beside
     the value in `_read_gnss_vtec`).
  2. The map at the path midpoint (`GimStore.vtec`, with midpoint = the great-circle
     midpoint of receiver and transmitter from `STATION_COORDS`): `anchor_status =
     ANCHORED_GIM`.
  3. Group-delay TEC, as now.
  4. None.
- **The midpoint fits better than overhead.** The current GNSS anchor uses overhead
  VTEC for every path. The map gives each path its own value, so where both exist and
  the GNSS row lacks calibration, the map wins.
- **New output columns** beside `anchor_tec_tecu` and `anchor_status`:
  - `anchor_sigma_tecu` (new; GNSS rows get 1 TECU, group-delay rows their fit's
    uncertainty, or NaN where none exists);
  - `anchor_product`, for example `COD0OPSP0D`;
  - `anchor_age_h`.
- Bump the product's schema version in hamsci-dsp (`schemas/l3_dtec_v1.json` →
  v2, `registry.json`), following the existing L-product versioning.
- **Config:** `[physics_fusion] gim_dir`, default `/var/lib/timestd/ionex`; empty
  turns the map anchor off. (Not `ionex_dir`: the service already uses that name for
  its own output folder.)

### 5. The timing check: log, do not change

- **Who computes it:** the physics fusion service (hamsci-physics), once every
  10 minutes, off the timing processes. No `timestd-metrology@` or hf-timestd fusion
  process loads a map or writes a row; B4's CPU placement stays untouched. The service
  builds its own `HFPropagationModel` from hamsci-dsp. It draws on the same
  IonoDataService sources and cache as the timing processes, so it sees the same
  profile they use.
- **Where on the path:** at each point where `_evaluate_mode` integrates the profile
  (the first reflection point, 1/(2n) of the path), one row per mode the model
  evaluates. So the logged profile TEC equals the profile the delay used, and Step B
  scales exactly that profile.
- **hamsci-dsp `propagation/model.py`:** add optional fields to `ModeArrival` (one per
  mode, not `PropagationPrediction`):
  - `profile_vtec_tecu`, ∫Ne dh over the profile's altitude grid at that point;
  - `profile_top_km`;
  - `profile_source`;
  - `ref_lat`, `ref_lon`.

  The map's value at the same point comes from the caller's `GimStore`; the model
  itself does not read maps. The delay stays exactly as before; a test proves it.
- **`profile_source`:** `wamipe3d` for a WAM-IPE 3-D grid profile, or
  `chapman:<giro|iri|climatology>` for a Chapman layer built from 2-D parameters. This
  needs `hamsci_dsp/ionosphere/data_service.py` to return the source with the profile
  (a new return field or a companion call; builder's call).
- **Persist** one row per transmitter, frequency and mode every 10 minutes, in a new
  L2 product `iono_tec_check` (schema in hamsci-dsp `schemas/`, registered):
  - time, receiver, transmitter, frequency, mode, `ref_lat`, `ref_lon`,
    `profile_source`, `profile_vtec_tecu`, `profile_top_km`, `gim_vtec_tecu`,
    `gim_sigma_tecu`, `gim_product`, `gim_age_h`;
  - keep at least 30 days.
- The profile's ∫Ne dh covers only the profile's altitude range (typically to 1000 km
  or less), while the map's TEC reaches GNSS orbit, so the two will differ even when
  both are right. Record the profile's top altitude too, so that the Step B analysis
  can allow for the plasmasphere.

## Step B, outline only (decide after Step A's log)

- **When:** after a week of `iono_tec_check` rows from several stations without
  GNSS and two with GNSS (B4, ND).
- **Question:** does the profile's bottomside TEC miss the map's (less a plasmasphere
  share of about 1–3 TECU at night, the size seen in the 12-23 Madrigal comparison) by
  more than the map's own sigma, persistently?
- **If yes:** scale NmF2 of the WAM-IPE/GIRO profile so its TEC matches, which moves
  foF2 by the square root of the ratio and so moves the reflection height and the delay.
  Only where GIRO has no ionosonde within ~1000 km of the midpoint. Rob reviews; a
  timing canary on B4 and SIGMA measures arrival residuals against today's model.
- **If no:** close Step B and record why.

## Tests (Step A)

- **Parser:**
  - an `EXPONENT -1` file and a hand-made `EXPONENT 0` file give the same TEC;
  - a 9999 cell yields no value;
  - a time outside the file returns None.
- **Store:**
  - ranking across five files for one day picks FIN, then RAP, then COD RAP, then P0D;
  - a gap in coverage returns None, not a clamped value;
  - the rotated time interpolation keeps a synthetic Gaussian bulge that moves 15° per
    hour at the right longitude midway between two maps (the plain blend fails this test);
  - `age_h` and `sigma_tecu` follow the table.
- **Anchor:**
  - an uncalibrated GNSS row gives way to the map;
  - a calibrated row wins;
  - no GNSS and no map falls through to group delay;
  - the new columns write and read back.
- **Timing check:**
  - with the same inputs, every `ModeArrival` delay equals the delay before the
    change, to the bit;
  - the new fields fill;
  - `profile_source` reads `wamipe3d` for a grid profile and `chapman:giro` for a
    GIRO-built one;
  - `_find_ionex_file` ignores a COD file for today in the same folder.
- **Mirror:**
  - P0D and P1D are fetched for today and tomorrow and refreshed on a later run;
  - a past day's forecast is not fetched again;
  - prune covers the new names.

## What it touches, and how it ships

| Repo | Files | Ships by |
|---|---|---|
| wsprdaemon-server | `sigmondb/ionex_mirror.py`, tests | wd30 pull and restart of the timer; no station release |
| hf-timestd | `scripts/ionex_integration.py`, `scripts/download_ionex_daily.sh`, `systemd/timestd-ionex-download.timer` | sigmond release pin |
| hamsci-dsp | `ionosphere/ionex.py`, new `ionosphere/gim.py`, `ionosphere/model.py` (`_find_ionex_file`), `ionosphere/data_service.py` (profile source), `propagation/model.py` (`ModeArrival` fields), `schemas/l3_dtec_v2.json`, new `schemas/l2_iono_tec_check_v1.json`, `schemas/registry.json` | its release, then hf-timestd's and hamsci-physics's pins |
| hamsci-physics | `physics_fusion_service.py` (anchor, transmitter table, timing-check writer), config example, docs | sigmond release pin |

Order: the mirror first (it harms nothing), then hamsci-dsp, then hf-timestd and
hamsci-physics in one sigmond release. A full release suits this better than a point
release: it adds a feature and moves more than two pins.

## Left to the builder

- The station and mirror timers' exact times, within the constraints above.
- How `data_service.py` hands back the profile source.
- The schema-version mechanics, following the existing L-products.

## Calls made in writing this (for Michael to check)

- The sigma table (final 2, rapid 3, forecast 5 TECU, plus 0.1 per hour of forecast age).
- A map anchor beats an uncalibrated GNSS VTEC.
- The midpoint, not the receiver's zenith, as the map anchor point.
- Mirror and station downloads every three hours; `max_age_h = 48`.
- The timing check runs in the physics fusion service, not in the timing processes.
- One check row per mode, at the reflection point the delay integration uses.
- The old IONEX lookup matches IGS names only, so no delay can change.
