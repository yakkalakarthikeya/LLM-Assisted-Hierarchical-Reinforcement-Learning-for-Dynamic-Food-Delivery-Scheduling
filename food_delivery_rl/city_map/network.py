"""Directed road routing from an attributed OpenStreetMap extract."""
from functools import lru_cache
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from ..simulator.spatial import SpatialPath

EARTH_KM = 6371.0088

def haversine(a, b):
    lat1, lon1, lat2, lon2 = map(radians, (*a, *b))
    h = sin((lat2-lat1)/2)**2 + cos(lat1)*cos(lat2)*sin((lon2-lon1)/2)**2
    return 2 * EARTH_KM * asin(min(1.0, sqrt(h)))

def _xyz(points):
    a = np.radians(np.asarray(points, dtype=float))
    lat, lon = a[:, 0], a[:, 1]
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))

def direction(tags):
    for key in ("motorcycle", "motor_vehicle", "vehicle", "access"):
        if tags.get(key) in ("no", "private"):
            return 0
        if tags.get(key) in ("yes", "permissive", "designated"):
            break
    value = next((tags[k] for k in ("oneway:motorcycle", "oneway:motor_vehicle", "oneway:vehicle", "oneway") if k in tags), None)
    if value in ("-1", "reverse"):
        return -1
    if value in ("yes", "1", "true"):
        return 1
    if value in ("no", "0", "false"):
        return 2
    return 1 if tags.get("junction") == "roundabout" or tags.get("highway") == "motorway" else 2

class RoadNetwork:
    kind = "hyderabad"
    def __init__(self, path):
        self.path_file = Path(path)
        metadata = self.path_file.with_suffix(".metadata.json")
        if not self.path_file.exists() or not metadata.exists():
            raise FileNotFoundError("Hyderabad road cache missing. Run python -m food_delivery_rl.city_map.download")
        self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        self.bounds = tuple(self.metadata["bounds"])
        south, west, north, east = self.bounds
        raw = json.loads(self.path_file.read_text(encoding="utf-8"))
        nodes = {e["id"]: (e["lat"], e["lon"]) for e in raw["elements"] if e["type"] == "node"
                 and south <= e["lat"] <= north and west <= e["lon"] <= east}
        graph = nx.DiGraph()
        for way in raw["elements"]:
            if way["type"] != "way":
                continue
            tags = way.get("tags", {})
            d = direction(tags)
            if not d:
                continue
            for u, v in zip(way.get("nodes", []), way.get("nodes", [])[1:]):
                if u not in nodes or v not in nodes or u == v:
                    continue
                length = haversine(nodes[u], nodes[v])
                if length <= 0:
                    continue
                edges = ((u,v),) if d == 1 else ((v,u),) if d == -1 else ((u,v),(v,u))
                for a, b in edges:
                    if not graph.has_edge(a,b) or length < graph[a][b]["length"]:
                        graph.add_edge(a,b,length=length, name=tags.get("name", ""), highway=tags.get("highway", ""))
        if not graph:
            raise ValueError("OSM extract contains no usable roads")
        component = max(nx.strongly_connected_components(graph), key=len)
        self.graph = graph.subgraph(component).copy()
        self.coords = {n: nodes[n] for n in self.graph}
        self.ids = sorted(self.coords)
        self.by_coord = {self.coords[n]: n for n in self.ids}
        self.tree = cKDTree(_xyz([self.coords[n] for n in self.ids]))
        self.extent_km = haversine((south,west), (north,east))
        if len(self.ids) < 2:
            raise ValueError("OSM road graph has no connected routing component")

    def node(self, point):
        p = tuple(point)
        if p in self.by_coord:
            return self.by_coord[p]
        _, i = self.tree.query(_xyz([p])[0])
        return self.ids[int(i)]

    @lru_cache(maxsize=65536)
    def _path_nodes(self, u, v):
        if u == v:
            return SpatialPath((self.coords[u],), ())
        _, nodes = nx.bidirectional_dijkstra(self.graph, u, v, weight="length")
        lengths = tuple(self.graph[a][b]["length"] for a,b in zip(nodes, nodes[1:]))
        return SpatialPath(tuple(self.coords[n] for n in nodes), lengths)

    def path(self, a, b):
        return self._path_nodes(self.node(a), self.node(b))

    def air_distance(self, a, b):
        return haversine(a, b)

    def normalized(self, point):
        south, west, north, east = self.bounds
        return (point[1]-west)/(east-west), (point[0]-south)/(north-south)

    def sample(self, rng, count):
        return [self.coords[self.ids[int(i)]] for i in rng.integers(0, len(self.ids), count)]

    def display_edges(self):
        # One line per physical segment, including one-way streets.
        seen = set()
        for u, v in self.graph.edges:
            key = (min(u,v), max(u,v))
            if key not in seen:
                seen.add(key)
                yield self.coords[u], self.coords[v]

    def display_roads(self):
        seen = set()
        major = {"motorway", "trunk", "primary", "secondary", "motorway_link",
                 "trunk_link", "primary_link", "secondary_link"}
        for u, v, data in self.graph.edges(data=True):
            key = (min(u,v), max(u,v))
            if key not in seen:
                seen.add(key)
                yield self.coords[u], self.coords[v], data["highway"] in major

    def road_labels(self):
        named = {}
        for u, v, data in self.graph.edges(data=True):
            if data["name"] and data["highway"] in ("motorway", "trunk", "primary", "secondary"):
                named.setdefault(data["name"], []).append((u,v,data["length"]))
        labels = []
        for name, edges in sorted(named.items(), key=lambda item: -sum(e[2] for e in item[1]))[:24]:
            u,v,_ = max(edges, key=lambda e:e[2])
            a,b = self.coords[u], self.coords[v]
            labels.append([round((a[0]+b[0])/2,6), round((a[1]+b[1])/2,6), name])
        return labels

@lru_cache(maxsize=4)
def load_network(path, mtime_ns):
    return RoadNetwork(path)

def cached_network(path):
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run python -m food_delivery_rl.city_map.download")
    return load_network(str(p), p.stat().st_mtime_ns)
