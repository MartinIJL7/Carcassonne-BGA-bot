from collections import defaultdict

from .objects.side import Side
from .objects.terrain_type import TerrainType
from .objects.tile import Tile
from .tile_sets.base_deck import base_tile_counts, base_tiles


# BGA uses spot 1 for the road on these layouts. Confirmed in table 969579714
# through played road meeples and replay screenshots at moves 35, 39, and 51.
_ROAD_AT_SPOT_ONE = (
    range(9, 14),    # City corner and bend, including shields
    range(27, 30),   # City cap and left bend
    range(30, 33),   # City cap and right bend
    range(36, 40),   # City cap and straight road
    range(48, 57),   # Curved road
)


def confirmed_spot_feature(spot: dict) -> str | None:
    tile_id = spot["tileId"]
    if spot["id"] == f"partspot_{tile_id}_1" and any(tile_id in group for group in _ROAD_AT_SPOT_ONE):
        return "r0"
    return None


def engine_shape(tile: Tile) -> tuple:
    cities = [tuple(sorted(side // 2 for side in city)) for city in tile.city]
    roads = [tuple(sorted(side // 2 for side in (road.a, road.b) if side != Side.CENTER)) for road in tile.road]
    fields = [
        (tuple(sorted((port + 7) % 8 for port in farm.tile_connections)),
         tuple(sorted(city for city in cities if any(side // 2 in city for side in farm.city_sides))))
        for farm in tile.farms
    ]
    return tuple(sorted(cities)), tuple(sorted(roads)), tuple(sorted(fields)), tile.shield, tile.chapel


def bga_shape(features: list[dict]) -> tuple:
    cities = {feature["id"]: tuple(sorted(feature["ports"])) for feature in features if feature["kind"] == "city"}
    roads = [tuple(sorted(feature["ports"])) for feature in features if feature["kind"] == "road"]
    fields = [
        (tuple(sorted(feature["ports"])), tuple(sorted(cities[city] for city in feature["cities"])))
        for feature in features if feature["kind"] == "field"
    ]
    return (tuple(sorted(cities.values())), tuple(sorted(roads)), tuple(sorted(fields)),
            any(feature.get("shields") for feature in features), any(feature["kind"] == "monastery" for feature in features))


def rotate_features(features: list[dict], turns: int) -> list[dict]:
    rotated = []
    for feature in features:
        stride = 2 if feature["kind"] == "field" else 1
        ports = [(port + stride * turns) % (4 * stride) for port in feature["ports"]]
        rotated.append({**feature, "ports": ports})
    return rotated


class ReplayTiles:
    """Translate physical BGA tiles and feature slots to the engine's rules representation."""

    def __init__(self, catalog: dict):
        if set(catalog) != {str(tile_id) for tile_id in range(1, 73)}:
            raise ValueError("The capture does not have the 72 base-game BGA tile definitions.")
        self.features = {
            (int(tile_id), turns): rotate_features(features, turns)
            for tile_id, features in catalog.items() for turns in range(4)
        }
        by_bga_shape = defaultdict(list)
        for tile_id in range(1, 73):
            by_bga_shape[min(bga_shape(self.features[tile_id, turns]) for turns in range(4))].append(tile_id)
        by_engine_shape = defaultdict(list)
        for name, tile in base_tiles.items():
            by_engine_shape[min(engine_shape(tile.turn(turns)) for turns in range(4))].extend(
                [name] * base_tile_counts[name]
            )
        if {key: len(ids) for key, ids in by_bga_shape.items()} != {key: len(names) for key, names in by_engine_shape.items()}:
            raise ValueError("The BGA tile inventory differs from the engine's base-game inventory.")
        self.tiles = {}
        for shape, ids in by_bga_shape.items():
            for tile_id, name in zip(ids, by_engine_shape[shape]):
                base = base_tiles[name]
                rotations = [base.turn(turns) for turns in range(4)]
                for turns in range(4):
                    target = bga_shape(self.features[tile_id, turns])
                    self.tiles[tile_id, turns] = next(tile for tile in rotations if engine_shape(tile) == target)

    def base_tile(self, tile_id: int) -> Tile:
        return base_tiles[self.tiles[tile_id, 0].description]

    def feature_side(self, point: dict, feature_id: str) -> int:
        tile_id, turns = point["id"], point["turns"]
        feature = next(feature for feature in self.features[tile_id, turns] if feature["id"] == feature_id)
        tile = self.tiles[tile_id, turns]
        kind = feature["kind"]
        if kind == "field":
            ports = set(feature["ports"])
            return next(farm.farmer_positions[0] for farm in tile.farms
                        if {(port + 7) % 8 for port in farm.tile_connections} == ports)
        return Side.CENTER if kind == "monastery" else min(feature["ports"]) * 2

    def action_feature(self, point: dict, side: int, farmer: bool) -> str:
        tile_id, turns = point["id"], point["turns"]
        features = self.features[tile_id, turns]
        if farmer:
            return next(feature["id"] for feature in features if feature["kind"] == "field"
                        and self.feature_side(point, feature["id"]) == side)
        terrain = self.tiles[tile_id, turns].get_type(side)
        kind = {TerrainType.CITY: "city", TerrainType.ROAD: "road", TerrainType.CHAPEL: "monastery"}[terrain]
        return next(feature["id"] for feature in features if feature["kind"] == kind
                    and (kind == "monastery" or side // 2 in feature["ports"]))
