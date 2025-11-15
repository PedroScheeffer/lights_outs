from typing import List, Tuple, Dict
import numpy as np
from numpy import ndarray
from pyvis.network import Network
import networkx as nx
import json
import os


def print_game(matriz: ndarray, on="💡", off="⬛", sep=" ") -> str:
    if matriz.ndim != 2:
        raise ValueError("matriz must be 2D")

    board = ""
    for row in matriz:
        board = board + "\n" + sep.join(on if bool(v) else off for v in row)
    return board


def make_move(x: int, y: int, matriz: ndarray) -> ndarray | None:
    rows, cols = matriz.shape
    result = matriz.copy()  # Important: create a copy to avoid modifying original

    # Only support square matrices
    if rows != cols:
        return None

    # Check bounds
    if not (0 <= x < rows and 0 <= y < cols):
        return None

    def in_bounds(r: int, c: int) -> bool:
        return 0 <= r < rows and 0 <= c < cols

    # Toggle center and 4 adjacent cells
    # 1,1 1,2 1,3        1,2
    # 2,1 2,2 2,3 -> 2,1 2,2 2,3
    # 3,1 3,2 3,3        3,2
    # if we select 2,2 we toggle 2,2 1,2 3,2 2,1 2,3
    for r, c in [(x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
        if in_bounds(r, c):
            result[r, c] = not result[r, c]

    return result


class GameState:
    def __init__(self, matriz: ndarray, parent: 'GameState | None' = None):
        self.matriz = matriz.copy()  # Important: copy to avoid reference issues
        self.parent = parent
        self.children: List['GameState'] = []
        self.explored = False

    def get_matriz_str(self) -> str:
        """Get flattened representation of the matrix."""
        flatten = self.matriz.flatten().tolist()
        flatten = ''.join(['1' if v else '0' for v in flatten]) 
        return flatten

    def get_matriz_connections_str(self) -> str:
        response = self.get_matriz_str() + ","
        for child in self.children:
            response += child.get_matriz_str() + ","
        response += "\n"
        return response

    def __eq__(self, other: 'GameState') -> bool:
        """Check equality based on board configuration."""
        if not isinstance(other, GameState):
            return False
        return np.array_equal(self.matriz, other.matriz)

    def __hash__(self) -> int:
        """
        Make GameState hashable for use in sets/dicts.

        Hash is based on the flattened, immutable board state.
        """
        return hash(tuple(self.matriz.flatten()))

    def __repr__(self) -> str:
        """String representation of the game state."""
        return f"{self.get_matriz_str()}"


def get_all_possible_moves(state: GameState) -> List[Tuple[int, int]]:
    rows, cols = state.matriz.shape
    return [(r, c) for r in range(rows) for c in range(cols)]


def find_childs(node: GameState) -> List[ndarray]:
    moves = get_all_possible_moves(node)
    result = []

    for x, y in moves:
        child_matriz = make_move(x, y, node.matriz)

        # Check if this board state is already in results
        if not any(np.array_equal(child_matriz, existing) for existing in result):
            result.append(child_matriz)

    return result


def build_graph(root: GameState) -> List[GameState]:
    graph = []
    visited = set()  # Track visited states to avoid duplicates
    queue = [root]

    while queue:
        node = queue.pop(0)
        node_hash = hash(node)

        # Skip if already visited
        if node_hash in visited:
            continue

        visited.add(node_hash)
        graph.append(node)

        # Generate child states
        child_matrices = find_childs(node)

        for child_matriz in child_matrices:
            # Create GameState object for child
            child_state = GameState(child_matriz, parent=node)

            # Add to parent's children
            node.children.append(child_state)

            # Add to queue if not visited
            if hash(child_state) not in visited:
                queue.append(child_state)

    return graph


def print_graph_compact(graph: List[GameState]) -> None:
    print(f"Graph with {len(graph)} states:\n")

    for i, state in enumerate(graph):
        matrix_str = str(state.matriz.astype(int)).replace('\n', ' ')
        num_children = len(state.children)
        print(f"[{i}] {matrix_str} -> {num_children} children")


def create_network(graph: List[GameState]) -> Network:
    net = Network()
    for state in graph:
        state_id = state.get_matriz_str()
        net.add_node(state_id)

    for state in graph:
        state_id = state.get_matriz_str()
        for child in state.children:
            child_id = child.get_matriz_str()
            net.add_edge(state_id, child_id)

    return net


def load_graph_from_json(json_path: str, grid_size: int = 3) -> Dict[str, 'GameState']:
    """
    Load a game state graph from a JSON file created by the Rust solver.

    Args:
        json_path: Path to the JSON file
        grid_size: Size of the grid (2, 3, etc.)

    Returns:
        Dictionary mapping state strings to GameState objects
    """
    with open(json_path, 'r') as f:
        graph_dict = json.load(f)

    # Create GameState objects for each state
    states: Dict[str, GameState] = {}

    # First pass: create all GameState objects
    for state_str in graph_dict.keys():
        # Convert binary string to 2D numpy array
        matrix = string_to_matrix(state_str, grid_size)
        states[state_str] = GameState(matrix)

    # Second pass: link parent-child relationships
    for parent_str, children_strs in graph_dict.items():
        parent_state = states[parent_str]
        for child_str in children_strs:
            if child_str in states:  # Ensure child exists
                child_state = states[child_str]
                parent_state.children.append(child_state)
                child_state.parent = parent_state

    return states


def string_to_matrix(state_str: str, grid_size: int) -> ndarray:
    """
    Convert a binary string to a 2D numpy array.

    Args:
        state_str: Binary string (e.g., "000000010")
        grid_size: Size of the grid

    Returns:
        2D numpy array of booleans
    """
    if len(state_str) != grid_size * grid_size:
        raise ValueError(f"String length {len(state_str)} doesn't match grid size {grid_size}x{grid_size}")

    bits = [bool(int(c)) for c in state_str]
    return np.array(bits, dtype=bool).reshape((grid_size, grid_size))


def matrix_to_string(matriz: ndarray) -> str:
    """
    Convert a 2D numpy array to a binary string.

    Args:
        matriz: 2D numpy array of booleans

    Returns:
        Binary string representation
    """
    return ''.join(['1' if v else '0' for v in matriz.flatten()])


def create_network_from_dict(states: Dict[str, GameState]) -> Network:
    """
    Create a Pyvis network from a dictionary of GameState objects.

    Args:
        states: Dictionary of state strings to GameState objects

    Returns:
        Network object ready for visualization
    """
    net = Network()

    # Add all nodes
    for state_str in states.keys():
        net.add_node(state_str)

    # Add all edges
    for parent_str, parent_state in states.items():
        for child_state in parent_state.children:
            child_str = child_state.get_matriz_str()
            net.add_edge(parent_str, child_str)

    return net

if __name__ == "__main__":
    print("=== Lights Out Puzzle Solver ===\n")

    # Try to load from JSON file created by Rust
    json_file = "../lights_out_graph_human.json"

    if os.path.exists(json_file):
        print(f"Loading graph from {json_file}...\n")
        try:
            # Load the graph from JSON (3x3 grid)
            states = load_graph_from_json(json_file, grid_size=5)

            print(f"Successfully loaded {len(states)} states from JSON\n")

            # Display some info about the graph
            print("Sample states:")
            for i, (state_str, state) in enumerate(list(states.items())[:5]):
                matrix = states[state_str].matriz
                try:
                    print(f"\n[{i}] State: {state_str}")
                    print(print_game(matrix))
                except UnicodeEncodeError:
                    print(print_game(matrix, on="1", off="0"))

            print("\n" + "="*50)
            print(f"Total states: {len(states)}")
            print(f"Sample state edges: {list(states.items())[0][0]} has {len(list(states.items())[0][1].children)} children")

            # Create and visualize the network
            net = create_network_from_dict(states)
            net.show_buttons(filter_=['physics', 'layout'])
            net.show("lights_out_graph.html", notebook=False)
            print("\nNetwork visualization saved to lights_out_graph.html")

        except Exception as e:
            print(f"Error loading JSON: {e}")
    else:
        print(f"JSON file not found at {json_file}")
        print("Falling back to generating graph from scratch...\n")

        # Generate from scratch (old behavior)
        empty_vector = [False, False]
        matriz = np.array([empty_vector, empty_vector])
        root = GameState(matriz)

        print("Starting board state:")
        try:
            print(print_game(root.matriz))
        except UnicodeEncodeError:
            print(print_game(root.matriz, on="1", off="0"))
        print()

        print("Building state graph...")
        graph = build_graph(root)

        print(f"\nGraph built with {len(graph)} states\n")
        print_graph_compact(graph)

        net = create_network(graph)
        net.show_buttons(filter_=['physics', 'layout'])
        net.show("lights_out_2x2.html", notebook=False)