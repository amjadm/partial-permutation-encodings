"""Strict TSPLIB95 EUC_2D parsing for the Article 01 v2 benchmark arm."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import hypot
from pathlib import Path
from typing import Sequence

import numpy as np

from .experiments import BASE_NAMESPACE, Instance


SELECTED_TSPLIB = (
    "eil51", "berlin52", "st70", "eil76", "pr76", "rat99",
    "kroA100", "rd100", "eil101", "lin105", "pr107", "ch150",
)

PUBLISHED_OPTIMA = {
    "eil51": 426, "berlin52": 7542, "st70": 675, "eil76": 538,
    "pr76": 108159, "rat99": 1211, "kroA100": 21282, "rd100": 7910,
    "eil101": 629, "lin105": 14379, "pr107": 44303, "ch150": 6528,
}


def generate_v2_path(n: int, instance_id: int) -> Instance:
    """Generate a path instance in a namespace disjoint from all v1 instances."""
    rng = np.random.default_rng(np.random.SeedSequence(
        [BASE_NAMESPACE, 200, n, instance_id]))
    nodes = tuple(float(x) for x in rng.random(n))
    matrix = rng.random((n, n))
    np.fill_diagonal(matrix, 0.0)
    edges = tuple(tuple(float(x) for x in row) for row in matrix)
    return Instance("path", n, instance_id, nodes, edge_values=edges)


def euc_2d_distance(a: tuple[float, float], b: tuple[float, float]) -> int:
    """TSPLIB95 nint Euclidean distance, equivalent to int(distance + 0.5)."""
    return int(hypot(a[0] - b[0], a[1] - b[1]) + 0.5)


@dataclass(frozen=True)
class TSPLIBInstance:
    name: str
    instance_id: int
    coordinates_all: tuple[tuple[float, float], ...]
    edge_values: tuple[tuple[int, ...], ...]
    maximum_edge: int
    source_sha256: str
    published_optimum: int
    family: str = "tsplib"

    @property
    def n(self) -> int:
        """Number of selectable customers; TSPLIB node 1 is excluded as depot."""
        return len(self.coordinates_all) - 1

    @property
    def max_edge(self) -> int:
        return self.maximum_edge

    def raw_length(self, candidate: Sequence[int]) -> int:
        if not candidate:
            raise ValueError("candidate must not be empty")
        if len(candidate) != len(set(candidate)) or any(x < 0 or x >= self.n for x in candidate):
            raise ValueError("candidate must contain distinct in-range customer IDs")
        nodes = (0,) + tuple(item + 1 for item in candidate) + (0,)
        return sum(self.edge_values[a][b] for a, b in zip(nodes, nodes[1:]))

    def objective(self, candidate: Sequence[int]) -> float:
        k = len(candidate)
        return self.raw_length(candidate) / ((k + 1) * self.max_edge)

    def as_dict(self) -> dict:
        return {
            "family": self.family, "name": self.name,
            "instance_id": self.instance_id, "dimension": self.n + 1,
            "customer_count": self.n, "depot_tsplib_node": 1,
            "edge_weight_type": "EUC_2D", "distance_rule": "int(sqrt(dx^2+dy^2)+0.5)",
            "normalization": "raw_length / ((k+1)*max_edge)",
            "max_edge": self.max_edge, "published_full_tour_optimum": self.published_optimum,
            "source_sha256": self.source_sha256,
            "coordinates_all": self.coordinates_all,
        }


def _fields_and_coordinates(text: str) -> tuple[dict[str, str], dict[int, tuple[float, float]]]:
    fields: dict[str, str] = {}
    coordinates: dict[int, tuple[float, float]] = {}
    in_coordinates = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "NODE_COORD_SECTION":
            in_coordinates = True
            continue
        if line == "EOF":
            break
        if in_coordinates:
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"malformed coordinate line: {line!r}")
            node = int(parts[0])
            if node in coordinates:
                raise ValueError(f"duplicate node ID {node}")
            coordinates[node] = (float(parts[1]), float(parts[2]))
        elif ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
    return fields, coordinates


def parse_tsplib_text(text: str, instance_id: int, source_hash: str = "in-memory"
                       ) -> TSPLIBInstance:
    fields, coordinate_map = _fields_and_coordinates(text)
    name = fields.get("NAME")
    if name not in PUBLISHED_OPTIMA:
        raise ValueError(f"unapproved or unknown TSPLIB instance {name!r}")
    if fields.get("TYPE") != "TSP" or fields.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
        raise ValueError("v2 accepts only TYPE TSP with EDGE_WEIGHT_TYPE EUC_2D")
    dimension = int(fields["DIMENSION"])
    if sorted(coordinate_map) != list(range(1, dimension + 1)):
        raise ValueError("node IDs must be exactly 1..DIMENSION")
    coordinates = tuple(coordinate_map[node] for node in range(1, dimension + 1))
    edges = tuple(tuple(euc_2d_distance(a, b) for b in coordinates) for a in coordinates)
    maximum_edge = max(max(row) for row in edges)
    return TSPLIBInstance(name, instance_id, coordinates, edges, maximum_edge, source_hash,
                           PUBLISHED_OPTIMA[name])


def load_tsplib(path: Path, instance_id: int) -> TSPLIBInstance:
    payload = path.read_bytes()
    return parse_tsplib_text(payload.decode("ascii"), instance_id,
                             sha256(payload).hexdigest())


def parse_tour_text(text: str) -> tuple[int, ...]:
    in_tour = False
    nodes: list[int] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line == "TOUR_SECTION":
            in_tour = True
            continue
        if not in_tour:
            continue
        for token in line.split():
            node = int(token) if token not in {"EOF"} else -1
            if node == -1:
                return tuple(nodes)
            nodes.append(node)
    raise ValueError("tour has no -1 terminator")


def validate_published_tour(instance: TSPLIBInstance, tour_text: str) -> int:
    tour = parse_tour_text(tour_text)
    dimension = instance.n + 1
    if len(tour) != dimension or set(tour) != set(range(1, dimension + 1)):
        raise ValueError("tour is not a permutation of 1..DIMENSION")
    depot_position = tour.index(1)
    rotated = tour[depot_position:] + tour[:depot_position]
    customers = tuple(node - 2 for node in rotated[1:])
    raw = instance.raw_length(customers)
    if raw != instance.published_optimum:
        raise ValueError(f"tour length {raw} != published optimum {instance.published_optimum}")
    return raw
