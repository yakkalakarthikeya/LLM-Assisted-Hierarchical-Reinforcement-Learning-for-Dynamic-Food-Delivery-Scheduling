"""Optional OSM land cover and place labels for the local vector basemap."""
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = "17.418,78.326,17.472,78.414"
QUERY = f"""[out:json][timeout:90];(
way["natural"~"^(water|wood|scrub|grassland|wetland)$"]({BOUNDS});
way["leisure"~"^(park|garden|pitch|golf_course|nature_reserve)$"]({BOUNDS});
way["landuse"~"^(grass|forest|meadow|recreation_ground|reservoir|industrial|commercial)$"]({BOUNDS});
relation["natural"="water"]({BOUNDS});
node["place"~"^(suburb|neighbourhood|quarter|locality)$"]["name"]({BOUNDS});
way["highway"~"^(motorway|trunk|primary|secondary|tertiary|residential|unclassified|living_street|service)(_link)?$"]({BOUNDS});
);out geom;"""

if __name__ == "__main__":
    response = requests.get("https://overpass-api.de/api/interpreter", params={"data": QUERY},
                            headers={"User-Agent":"HyderabadDeliveryResearch/0.2"}, timeout=110)
    response.raise_for_status()
    data = response.json()
    if data.get("remark") or not data.get("elements"):
        raise RuntimeError("Incomplete OSM response")
    path = ROOT / "data/hyderabad/context.json"
    output = dict(query=QUERY, attribution="© OpenStreetMap contributors",
                  timestamp=data["osm3s"]["timestamp_osm_base"], areas=[], places=[], roads=[])
    for e in data["elements"]:
        tag = e.get("tags", {})
        if "highway" in tag and e.get("geometry"):
            kind = tag["highway"].split("_")[0]
            level = 2 if kind in ("motorway", "trunk", "primary", "secondary") else int(kind=="tertiary")
            output["roads"].append([level, [[round(p["lat"],6), round(p["lon"],6)] for p in e["geometry"]]])
            continue
        if e["type"] == "node":
            output["places"].append([e["lat"], e["lon"], tag.get("name:en", tag["name"])])
            continue
        kind = ("water" if tag.get("natural") in ("water","wetland") or tag.get("landuse")=="reservoir"
                else "business" if tag.get("landuse") in ("industrial","commercial") else "green")
        for way in e.get("members", [e]):
            g = way.get("geometry", [])
            if len(g) >= 4 and g[0] == g[-1] and way.get("role") != "inner":
                output["areas"].append([kind, [[round(p["lat"],6), round(p["lon"],6)] for p in g]])
    path.write_text(json.dumps(output, separators=(",",":")), encoding="utf-8")
    print(len(output["areas"]), "areas", output["places"])
