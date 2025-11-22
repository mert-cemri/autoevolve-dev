# EVOLVE-BLOCK-START
"""Graph coloring for OpenEvolve"""
import numpy as np
from typing import Dict, List


def color_graph(num_vertices: int, num_edges: int, graph: Dict[int, List[int]]) -> Dict[int, int]:
    """
    Assigns colors to each vertex of the graph.

    Args:
        graph: Adjacency list representation of the graph.
               Keys are vertices, values are lists of neighbors.

    Returns:
        A dictionary mapping vertex -> assigned color (1..k).
    """
    vertices = num_vertices
    edges = num_edges
    coloring: Dict[int, int] = {}
    for idx, v in enumerate(sorted(graph.keys()), start=1):
        coloring[v] = idx  # assign unique color = index
    return coloring
# EVOLVE-BLOCK-END
