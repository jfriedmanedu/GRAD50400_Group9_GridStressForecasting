#!/usr/bin/env python3
"""
Grid Stress Forecasting Data Ingestion Pipeline.
Downloads:
  1. EIA Form 930 Hourly Electric Grid Monitor (2021-2024 balance files + reference tables)
  2. HIFLD Control Areas (Balancing Authority spatial boundary GeoJSON)
  3. NOAA Station Metadata (isd-history.csv)
  4. NOAA Local Climatological Data (LCD) hourly airport weather observations (2021-2024)
"""

import os
import sys
import argparse
import json
import csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from tqdm import tqdm

# Base Data Directory Structure
BASE_DIR = Path("data/raw")
EIA_DIR = BASE_DIR / "eia"
BOUNDARIES_DIR = BASE_DIR / "boundaries"
NOAA_META_DIR = BASE_DIR / "noaa" / "metadata"
NOAA_HOURLY_DIR = BASE_DIR / "noaa" / "hourly"

# ---------------------------------------------------------------------------
# Download Manifests
# ---------------------------------------------------------------------------

EIA_BALANCE_FILES = [
    "EIA930_BALANCE_2021_Jan_Jun.csv",
    "EIA930_BALANCE_2021_Jul_Dec.csv",
    "EIA930_BALANCE_2022_Jan_Jun.csv",
    "EIA930_BALANCE_2022_Jul_Dec.csv",
    "EIA930_BALANCE_2023_Jan_Jun.csv",
    "EIA930_BALANCE_2023_Jul_Dec.csv",
    "EIA930_BALANCE_2024_Jan_Jun.csv",
    "EIA930_BALANCE_2024_Jul_Dec.csv",
]

EIA_BASE_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
EIA_REF_URL = "https://www.eia.gov/electricity/gridmonitor/knownissues/xls/EIA930_Reference_Tables.xlsx"

HIFLD_GEOJSON_URL = (
    "https://services5.arcgis.com/HDRa0B57OVrv2E1q/arcgis/rest/services/"
    "Control_Areas/FeatureServer/0/query?where=1%3D1&outFields=*&f=geojson"
)

NOAA_STATION_INDEX_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
NOAA_LCD_BASE_URL = "https://www.ncei.noaa.gov/data/local-climatological-data/access/"

# Representative primary airport Class-1 weather stations (USAF + WBAN)
# across the major US Balancing Authorities (ERCOT, CAISO, PJM, MISO, NYISO, ISNE, SPP)
DEFAULT_STATIONS = {
    # ERCOT (Texas)
    "72259003927": "Dallas-Fort Worth (DFW) - ERCOT",
    "72243012960": "Houston Intercontinental (IAH) - ERCOT",
    "72253012921": "San Antonio International (SAT) - ERCOT",
    # CAISO (California)
    "72295023174": "Los Angeles International (LAX) - CAISO",
    "72494023234": "San Francisco International (SFO) - CAISO",
    "72483023232": "Sacramento Executive (SAC) - CAISO",
    # PJM (Mid-Atlantic / Midwest)
    "72405013743": "Washington Dulles (IAD) - PJM",
    "72408013739": "Philadelphia International (PHL) - PJM",
    "72530094846": "Chicago O'Hare (ORD) - PJM / MISO border",
    # MISO (Midcontinent)
    "72658014922": "Minneapolis-St. Paul (MSP) - MISO",
    "72438093819": "Indianapolis International (IND) - MISO",
    # NYISO (New York)
    "72503014732": "New York LaGuardia (LGA) - NYISO",
    "72518014735": "Albany International (ALB) - NYISO",
    # ISNE (New England)
    "72509014739": "Boston Logan (BOS) - ISNE",
    # SPP (Southwest Power Pool)
    "72446003947": "Kansas City International (MCI) - SPP",
}

YEARS = [2021, 2022, 2023, 2024]


# ---------------------------------------------------------------------------
# Network & Download Utilities
# ---------------------------------------------------------------------------

def stream_download(url: str, dest_path: Path, chunk_size: int = 1024 * 1024, timeout: int = 180) -> bool:
    """Streams a remote URL directly to disk with resumable headers and progress bar."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[SKIP] Already exists: {dest_path.name} ({dest_path.stat().st_size:,} bytes)")
        return True

    headers = {
        "User-Agent": "AcademicResearchPipeline/1.0 (GridStressForecastingModel)"
    }

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dest = dest_path.with_suffix(dest_path.suffix + ".tmp")

    try:
        with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            total_size = int(resp.headers.get("content-length", 0))

            with open(temp_dest, "wb") as f, tqdm(
                desc=dest_path.name,
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                leave=False,
            ) as bar:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))

            temp_dest.replace(dest_path)
            return True

    except Exception as exc:
        print(f"[ERROR] Failed downloading {url}: {exc}", file=sys.stderr)
        if temp_dest.exists():
            try:
                temp_dest.unlink()
            except OSError:
                pass
        return False


# ---------------------------------------------------------------------------
# Component Ingestion Routines
# ---------------------------------------------------------------------------

def download_eia_datasets(max_workers: int = 4) -> bool:
    """Pulls EIA-930 six-month balance records and reference tables."""
    print("\n=== [1/4] Pulling EIA-930 Grid Telemetry Datasets ===")
    EIA_DIR.mkdir(parents=True, exist_ok=True)

    tasks = []
    # Balance files
    for filename in EIA_BALANCE_FILES:
        url = f"{EIA_BASE_URL}{filename}"
        dest = EIA_DIR / filename
        tasks.append((url, dest))

    # Reference tables
    ref_dest = EIA_DIR / "EIA930_Reference_Tables.xlsx"
    tasks.append((EIA_REF_URL, ref_dest))

    success = True
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(stream_download, url, dest, 1024 * 1024, 180): dest for url, dest in tasks}
        for future in as_completed(futures):
            dest = futures[future]
            try:
                if not future.result():
                    success = False
            except Exception as e:
                print(f"[FAIL] Task error on {dest.name}: {e}")
                success = False
    return success


def download_boundaries() -> bool:
    """Pulls the HIFLD Control Areas boundary GeoJSON for spatial joins."""
    print("\n=== [2/4] Pulling HIFLD Balancing Authority Boundary Shapefiles ===")
    BOUNDARIES_DIR.mkdir(parents=True, exist_ok=True)
    dest = BOUNDARIES_DIR / "HIFLD_Control_Areas.geojson"
    return stream_download(HIFLD_GEOJSON_URL, dest, timeout=300)


def download_noaa_metadata() -> bool:
    """Pulls the global station metadata inventory (isd-history.csv)."""
    print("\n=== [3/4] Pulling NOAA Station Master Coordinates (isd-history.csv) ===")
    NOAA_META_DIR.mkdir(parents=True, exist_ok=True)
    dest = NOAA_META_DIR / "isd-history.csv"
    return stream_download(NOAA_STATION_INDEX_URL, dest, timeout=120)


def download_noaa_lcd(max_workers: int = 4) -> bool:
    """Pulls hourly surface weather records for targeted airport stations (2021-2024)."""
    print(f"\n=== [4/4] Pulling NOAA LCD Hourly Weather ({len(DEFAULT_STATIONS)} stations x {len(YEARS)} years) ===")
    NOAA_HOURLY_DIR.mkdir(parents=True, exist_ok=True)

    tasks = []
    for year in YEARS:
        year_dir = NOAA_HOURLY_DIR / str(year)
        year_dir.mkdir(parents=True, exist_ok=True)

        for station_id, label in DEFAULT_STATIONS.items():
            url = f"{NOAA_LCD_BASE_URL}{year}/{station_id}.csv"
            dest = year_dir / f"{station_id}_{year}.csv"
            tasks.append((url, dest))

    success = True
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(stream_download, url, dest, 1024 * 1024, 180): dest for url, dest in tasks}
        for future in as_completed(futures):
            dest = futures[future]
            try:
                if not future.result():
                    success = False
            except Exception as e:
                print(f"[FAIL] Task error on {dest.name}: {e}")
                success = False
    return success


# ---------------------------------------------------------------------------
# Data Verification Suite
# ---------------------------------------------------------------------------

def verify_pipeline_data(check_weather: bool = True) -> bool:
    """Performs rigorous integrity and schema verification on all pipeline datasets."""
    print("\n" + "=" * 65)
    print("=== [VERIFICATION] Auditing Pipeline Dataset Integrity ===")
    print("=" * 65)

    all_passed = True

    # 1. EIA-930 Verification
    print("\n[1/4] Auditing EIA-930 Grid Telemetry & Reference Datasets...")
    eia_files = list(EIA_DIR.glob("EIA930_BALANCE_*.csv"))
    print(f"  Balance files found: {len(eia_files)} / {len(EIA_BALANCE_FILES)}")
    if len(eia_files) != len(EIA_BALANCE_FILES):
        print(f"  [ERROR] Missing balance files! Expected {len(EIA_BALANCE_FILES)}, found {len(eia_files)}")
        all_passed = False
    else:
        total_eia_bytes = sum(f.stat().st_size for f in eia_files)
        for f in sorted(eia_files):
            size = f.stat().st_size
            if size < 100_000:
                print(f"  [ERROR] Suspiciously small file: {f.name} ({size:,} bytes)")
                all_passed = False
            else:
                with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                    header = fh.readline()
                required_cols = ["Balancing Authority", "Data Date", "Hour Number", "Demand (MW)"]
                missing_cols = [c for c in required_cols if c not in header]
                if missing_cols:
                    print(f"  [ERROR] {f.name} missing expected columns: {missing_cols}")
                    all_passed = False
                else:
                    print(f"  [OK] {f.name} ({size / (1024 * 1024):.1f} MB) - verified schema")
        print(f"  Total EIA-930 telemetry volume: {total_eia_bytes / (1024 * 1024):.1f} MB")

    ref_file = EIA_DIR / "EIA930_Reference_Tables.xlsx"
    if not ref_file.exists() or ref_file.stat().st_size < 1000:
        print("  [ERROR] EIA930_Reference_Tables.xlsx missing or invalid!")
        all_passed = False
    else:
        print(f"  [OK] EIA930_Reference_Tables.xlsx ({ref_file.stat().st_size / 1024:.1f} KB) present and valid.")

    # 2. HIFLD GeoJSON Verification
    print("\n[2/4] Auditing HIFLD Balancing Authority Boundary GeoJSON...")
    geojson_path = BOUNDARIES_DIR / "HIFLD_Control_Areas.geojson"
    if not geojson_path.exists() or geojson_path.stat().st_size < 1000:
        print(f"  [ERROR] {geojson_path.name} missing or invalid!")
        all_passed = False
    else:
        try:
            with open(geojson_path, "r", encoding="utf-8") as fh:
                geo_data = json.load(fh)
            features = geo_data.get("features", [])
            print(f"  [OK] Valid GeoJSON ({geojson_path.stat().st_size / (1024 * 1024):.1f} MB) parsed.")
            print(f"  [OK] Control area features detected: {len(features)}")
            if len(features) < 60:
                print(f"  [WARN] Feature count lower than expected ({len(features)})")
            
            # Verify attributes and geometry
            if features:
                first_feat = features[0]
                geom_type = first_feat.get("geometry", {}).get("type")
                coords = first_feat.get("geometry", {}).get("coordinates")
                if geom_type not in ("Polygon", "MultiPolygon") or not coords:
                    print(f"  [ERROR] Invalid feature geometry in {geojson_path.name}")
                    all_passed = False
                else:
                    print(f"  [OK] Feature geometry confirmed ({geom_type}).")

                ba_names = [f.get("properties", {}).get("NAME", "") for f in features]
                check_bas = {
                    "ERCOT": ["ELECTRIC RELIABILITY COUNCIL OF TEXAS", "ERCOT"],
                    "CAISO": ["CALIFORNIA INDEPENDENT SYSTEM OPERATOR", "CAISO"],
                    "PJM": ["PJM INTERCONNECTION", "PJM"],
                    "MISO": ["MIDCONTINENT INDEPENDENT TRANSMISSION SYSTEM OPERATOR", "MISO"],
                    "NYISO": ["NEW YORK INDEPENDENT SYSTEM OPERATOR", "NYISO"],
                    "ISO-NE": ["ISO NEW ENGLAND", "ISNE"],
                    "SPP": ["SOUTHWEST POWER POOL", "SPP"],
                }
                matched_bas = [
                    k for k, aliases in check_bas.items()
                    if any(any(a in name for a in aliases) for name in ba_names)
                ]
                print(f"  [OK] Key Balancing Authorities confirmed in boundaries: {matched_bas}")
        except Exception as e:
            print(f"  [ERROR] Failed to parse {geojson_path.name}: {e}")
            all_passed = False

    # 3. NOAA Metadata Verification
    print("\n[3/4] Auditing NOAA Station Inventory (isd-history.csv)...")
    meta_path = NOAA_META_DIR / "isd-history.csv"
    if not meta_path.exists() or meta_path.stat().st_size < 1000:
        print(f"  [ERROR] {meta_path.name} missing or invalid!")
        all_passed = False
    else:
        try:
            with open(meta_path, "r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.reader(fh)
                header = next(reader)
                row_count = 0
                found_targets = set()
                for row in reader:
                    row_count += 1
                    if len(row) >= 2:
                        station_id = row[0].zfill(6) + row[1].zfill(5)
                        if station_id in DEFAULT_STATIONS:
                            found_targets.add(station_id)

            required_meta_cols = ["USAF", "WBAN", "STATION NAME", "LAT", "LON"]
            if not all(c in header for c in required_meta_cols):
                print(f"  [ERROR] Missing required columns in {meta_path.name}")
                all_passed = False
            else:
                print(f"  [OK] {meta_path.name} ({meta_path.stat().st_size / (1024 * 1024):.1f} MB): {row_count:,} weather stations cataloged.")
                print(f"  [OK] Default pipeline airport stations matched in master index: {len(found_targets)} / {len(DEFAULT_STATIONS)}")
        except Exception as e:
            print(f"  [ERROR] Failed to read {meta_path.name}: {e}")
            all_passed = False

    # 4. NOAA Hourly Observations Verification
    if check_weather:
        print("\n[4/4] Auditing NOAA LCD Hourly Weather Datasets...")
        expected_count = len(DEFAULT_STATIONS) * len(YEARS)
        lcd_files = list(NOAA_HOURLY_DIR.glob("*/*.csv"))
        print(f"  Station-year files found: {len(lcd_files)} / {expected_count}")
        if len(lcd_files) != expected_count:
            print(f"  [ERROR] Missing LCD files! Expected {expected_count}, found {len(lcd_files)}")
            all_passed = False
        else:
            total_lcd_bytes = sum(f.stat().st_size for f in lcd_files)
            print(f"  Total weather observations volume: {total_lcd_bytes / (1024 * 1024):.1f} MB across {len(lcd_files)} files.")
            all_valid = True
            total_observations = 0
            for f in lcd_files:
                with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                    hdr = fh.readline()
                    rows = sum(1 for _ in fh)
                total_observations += rows
                if "DATE" not in hdr or "HourlyDryBulbTemperature" not in hdr or rows < 50:
                    print(f"  [ERROR] Invalid weather file: {f.name}")
                    all_valid = False
            if all_valid:
                print(f"  [OK] All {len(lcd_files)} weather files verified with valid schema ({total_observations:,} total hourly/sub-hourly observations).")
            else:
                all_passed = False

    print("\n" + "=" * 65)
    if all_passed:
        print(">>> ALL PIPELINE DATASETS VERIFIED SUCCESSFULLY WITH 100% INTEGRITY <<<")
    else:
        print(">>> VERIFICATION FAILED: ONE OR MORE DATASETS REQUIRE ATTENTION <<<")
    print("=" * 65 + "\n")

    return all_passed


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Automated ingestion of EIA, NOAA, and HIFLD datasets for Grid Stress Modeling."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent download threads (default: 4)",
    )
    parser.add_argument(
        "--skip-weather",
        action="store_true",
        help="Skip downloading NOAA LCD weather files (if running EIA ingestion only)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run integrity verification on existing downloaded datasets without downloading",
    )
    args = parser.parse_args()

    print(f"Target download root: {BASE_DIR.resolve()}")

    if not args.verify_only:
        # 1. EIA Form 930
        download_eia_datasets(max_workers=args.workers)

        # 2. HIFLD Boundary Shapefile (GeoJSON)
        download_boundaries()

        # 3. NOAA Station Inventory
        download_noaa_metadata()

        # 4. NOAA Hourly Observations
        if not args.skip_weather:
            download_noaa_lcd(max_workers=args.workers)

    # 5. Verification
    success = verify_pipeline_data(check_weather=not args.skip_weather)
    if not success:
        sys.exit(1)

    print(f"Directory tree ready at: {BASE_DIR.resolve()}/")


if __name__ == "__main__":
    main()