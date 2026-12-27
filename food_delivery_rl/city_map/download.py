"""Download a bounded OSM road extract through Overpass."""
import argparse
import json
from pathlib import Path
import time
import requests

# South, west, north, east. This covers HITEC City and Madhapur.
BOUNDS = (17.425, 78.345, 17.465, 78.395)
ENDPOINT = "https://overpass-api.de/api/interpreter"
DEFAULT_PATH = Path("data/hyderabad/hitec_madhapur.osm.json")
ROAD_TYPES = "motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link|tertiary|tertiary_link|residential|unclassified|service|living_street"

def query_for(bounds):
    bbox = ",".join(str(v) for v in bounds)
    return (f'[out:json][timeout:90];way["highway"~"^({ROAD_TYPES})$"]'
            f'["area"!="yes"]({bbox});out body;>;out skel qt;')

def download(path=DEFAULT_PATH, endpoint=ENDPOINT, bounds=BOUNDS):
    response = requests.get(endpoint, params={"data": query_for(bounds)},
                            headers={"User-Agent": "HyderabadDeliveryResearch/0.1"},
                            timeout=120)
    response.raise_for_status()
    data = response.json()
    if data.get("remark") or not any(e.get("type") == "way" for e in data.get("elements", [])):
        raise ValueError(f"Overpass returned an incomplete extract: {data.get('remark', 'no ways')}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)
    path.with_suffix(".metadata.json").write_text(json.dumps(
        dict(bounds=list(bounds), endpoint=endpoint, downloaded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             osm_base=data.get("osm3s", {}).get("timestamp_osm_base"),
             attribution="© OpenStreetMap contributors", query=query_for(bounds)), indent=2), encoding="utf-8")
    return path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--endpoint", default=ENDPOINT)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.refresh:
        print(f"Using cached extract {args.output}")
        return
    try:
        print(f"Saved {download(args.output, args.endpoint)}")
    except (requests.RequestException, ValueError, OSError) as exc:
        parser.exit(1, f"Map download failed. Existing cache is unchanged. {exc}\n")

if __name__ == "__main__":
    main()
