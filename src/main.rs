use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::thread;

fn main() {
    const THREADS_AMOUNT: usize = 8;
    
    let board = Board::new(5);

    // Step 1: Generate all states (with symmetry reduction)
    println!("Generating all states with symmetry reduction...");
    let all_states = board.generate_all_states_with_symmetry();
    println!(
        "Found {} unique states (after symmetry reduction)",
        all_states.len()
    );

    // Step 2: Build adjacency map in parallel
    println!("Building adjacency map with {} threads...", THREADS_AMOUNT);
    let adjacency = build_adjacency_parallel(&all_states, THREADS_AMOUNT);

    // Step 3: Export to JSON
    println!("Exporting to JSON...");
    export_to_json_human(&adjacency, "lights_out_graph_human.json").unwrap();
    export_to_json_compact(&adjacency, "lights_out_graph_compact.json").unwrap();
    export_graph_format(&adjacency, "lights_out_graph_viz.json").unwrap();
    println!("Done!");
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct Board {
    size: usize,
    matriz: Vec<Vec<bool>>,
    #[serde(skip)]
    childs: Vec<String>,
}

impl Board {
    fn new(size: usize) -> Self {
        let matriz: Vec<Vec<bool>> = vec![vec![false; size]; size];
        let childs: Vec<String> = Vec::new();
        Board {
            size,
            matriz,
            childs,
        }
    }

    /// Convert board to u64 bitset for fast operations (only works for size <= 8)
    fn to_bitset(&self) -> u64 {
        let mut bits = 0u64;
        for (i, row) in self.matriz.iter().enumerate() {
            for (j, &cell) in row.iter().enumerate() {
                if cell {
                    bits |= 1u64 << (i * self.size + j);
                }
            }
        }
        bits
    }

    /// Create board from u64 bitset
    fn from_bitset(bits: u64, size: usize) -> Self {
        let mut matriz = vec![vec![false; size]; size];
        for i in 0..size {
            for j in 0..size {
                let idx = i * size + j;
                matriz[i][j] = (bits >> idx) & 1 == 1;
            }
        }
        Board {
            size,
            matriz,
            childs: Vec::new(),
        }
    }

    /// Get flattened string representation (e.g., "0011" for 2x2)
    fn get_matriz_str(&self) -> String {
        self.matriz
            .iter()
            .flat_map(|row| row.iter())
            .map(|&v| if v { '1' } else { '0' })
            .collect()
    }

    /// Fast string from bitset (avoids board allocation)
    fn bitset_to_string(bits: u64, size: usize) -> String {
        (0..size * size)
            .map(|i| if (bits >> i) & 1 == 1 { '1' } else { '0' })
            .collect()
    }

    /// Print the game board with custom characters
    fn print_game(&self, on: &str, off: &str, sep: &str) -> String {
        self.matriz
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&v| if v { on } else { off })
                    .collect::<Vec<_>>()
                    .join(sep)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Transpose the matrix (flip along diagonal)
    fn transpose(&self) -> Board {
        let mut result = self.clone();
        for r in 0..self.size {
            for c in 0..self.size {
                result.matriz[r][c] = self.matriz[c][r];
            }
        }
        result
    }

    /// Rotate 90 degrees clockwise
    fn rotate_90(&self) -> Board {
        let mut result = self.clone();
        for r in 0..self.size {
            for c in 0..self.size {
                result.matriz[r][c] = self.matriz[self.size - 1 - c][r];
            }
        }
        result
    }

    /// Flip horizontally (mirror left-right)
    fn flip_horizontal(&self) -> Board {
        let mut result = self.clone();
        for r in 0..self.size {
            for c in 0..self.size {
                result.matriz[r][c] = self.matriz[r][self.size - 1 - c];
            }
        }
        result
    }

    /// Flip vertically (mirror top-bottom)
    fn flip_vertical(&self) -> Board {
        let mut result = self.clone();
        for r in 0..self.size {
            for c in 0..self.size {
                result.matriz[r][c] = self.matriz[self.size - 1 - r][c];
            }
        }
        result
    }

    /// Get all 8 symmetries (4 rotations + 4 flipped rotations)
    fn get_all_symmetries(&self) -> Vec<Board> {
        let mut symmetries = Vec::new();

        // 4 rotations
        let mut current = self.clone();
        for _ in 0..4 {
            symmetries.push(current.clone());
            current = current.rotate_90();
        }

        // 4 flipped rotations
        let flipped = self.flip_horizontal();
        current = flipped.clone();
        for _ in 0..4 {
            symmetries.push(current.clone());
            current = current.rotate_90();
        }

        symmetries
    }

    /// Get the canonical form (smallest string representation among all symmetries)
    fn canonical_form(&self) -> String {
        self.get_all_symmetries()
            .iter()
            .map(|b| b.get_matriz_str())
            .min()
            .unwrap()
    }

    /// Check if this board is in canonical form
    fn is_canonical(&self) -> bool {
        self.get_matriz_str() == self.canonical_form()
    }

    /// Make a move at position (x, y), toggling the cell and its 4 adjacent cells
    /// Returns None if the move is out of bounds
    fn make_move(&self, x: usize, y: usize) -> Option<Board> {
        // Check bounds
        if x >= self.size || y >= self.size {
            return None;
        }

        let mut result = self.clone();

        // Toggle center and 4 adjacent cells (up, down, left, right)
        let positions = [
            (x, y),                 // center
            (x.wrapping_sub(1), y), // up
            (x + 1, y),             // down
            (x, y.wrapping_sub(1)), // left
            (x, y + 1),             // right
        ];

        for (r, c) in positions {
            if r < self.size && c < self.size {
                result.matriz[r][c] = !result.matriz[r][c];
            }
        }

        Some(result)
    }

    /// Get all possible moves (all valid board positions)
    fn get_all_possible_moves(&self) -> Vec<(usize, usize)> {
        (0..self.size)
            .flat_map(|r| (0..self.size).map(move |c| (r, c)))
            .collect()
    }

    /// Find all unique child states (one move away from current state)
    fn find_children(&self) -> Vec<Board> {
        let moves = self.get_all_possible_moves();
        let mut seen = HashSet::new();
        let mut result = Vec::new();

        for (x, y) in moves {
            if let Some(child_board) = self.make_move(x, y) {
                let id = child_board.get_matriz_str();
                if seen.insert(id) {
                    result.push(child_board);
                }
            }
        }
        result
    }

    /// Generate all reachable states from this board using BFS (no symmetry reduction)
    fn generate_all_states(&self) -> Vec<Board> {
        let mut all_states = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();

        let start_id = self.get_matriz_str();
        visited.insert(start_id);
        queue.push_back(self.clone());

        while let Some(current) = queue.pop_front() {
            all_states.push(current.clone());

            for child in current.find_children() {
                let child_id = child.get_matriz_str();
                if visited.insert(child_id) {
                    queue.push_back(child);
                }
            }
        }

        all_states
    }

    /// Generate all reachable states with symmetry reduction (optimized with bitsets)
    fn generate_all_states_with_symmetry(&self) -> Vec<Board> {
        if self.size > 8 {
            panic!("Bitset optimization only works for boards up to 8x8");
        }

        let mut all_states = Vec::new();
        let mut visited = HashSet::new(); // Tracks canonical forms as bitsets
        let mut queue = VecDeque::new();

        // Pre-compute move masks for faster neighbor generation
        let move_masks = Self::precompute_move_masks(self.size);

        let start_bits = self.to_bitset();
        let start_canonical = Self::canonical_bitset(start_bits, self.size);
        visited.insert(start_canonical);
        queue.push_back(start_bits);

        // Pre-allocate to reduce reallocations
        all_states.reserve(100000);
        visited.reserve(100000);

        let mut processed = 0;
        let print_interval = 10000;

        while let Some(current_bits) = queue.pop_front() {
            let current_canonical = Self::canonical_bitset(current_bits, self.size);

            // Only keep canonical forms
            if current_bits == current_canonical {
                all_states.push(Board::from_bitset(current_bits, self.size));
            }

            // Generate neighbors using XOR with move masks (very fast!)
            for &mask in &move_masks {
                let child_bits = current_bits ^ mask;
                let child_canonical = Self::canonical_bitset(child_bits, self.size);

                if visited.insert(child_canonical) {
                    queue.push_back(child_bits);
                }
            }

            processed += 1;
            if processed % print_interval == 0 {
                println!(
                    "  Processed: {} | Canonical: {} | Queue: {} | Visited: {}",
                    processed,
                    all_states.len(),
                    queue.len(),
                    visited.len()
                );
            }
        }

        println!(
            "  Final - Processed: {} | Canonical states: {}",
            processed,
            all_states.len()
        );

        all_states
    }

    /// Precompute move masks for each position (center + 4 neighbors)
    fn precompute_move_masks(size: usize) -> Vec<u64> {
        let mut masks = Vec::new();
        for r in 0..size {
            for c in 0..size {
                let mut mask = 0u64;
                let positions = [
                    (r as isize, c as isize),
                    (r as isize - 1, c as isize),
                    (r as isize + 1, c as isize),
                    (r as isize, c as isize - 1),
                    (r as isize, c as isize + 1),
                ];
                for (rr, cc) in positions {
                    if rr >= 0 && cc >= 0 && rr < size as isize && cc < size as isize {
                        let idx = rr as usize * size + cc as usize;
                        mask |= 1u64 << idx;
                    }
                }
                masks.push(mask);
            }
        }
        masks
    }

    /// Get canonical form of a bitset (smallest among all 8 symmetries)
    fn canonical_bitset(bits: u64, size: usize) -> u64 {
        let symmetries = [
            bits,
            Self::rotate_bitset(bits, size),
            Self::rotate_bitset(Self::rotate_bitset(bits, size), size),
            Self::rotate_bitset(
                Self::rotate_bitset(Self::rotate_bitset(bits, size), size),
                size,
            ),
            Self::flip_h_bitset(bits, size),
            Self::rotate_bitset(Self::flip_h_bitset(bits, size), size),
            Self::rotate_bitset(
                Self::rotate_bitset(Self::flip_h_bitset(bits, size), size),
                size,
            ),
            Self::rotate_bitset(
                Self::rotate_bitset(
                    Self::rotate_bitset(Self::flip_h_bitset(bits, size), size),
                    size,
                ),
                size,
            ),
        ];
        *symmetries.iter().min().unwrap()
    }

    /// Rotate bitset 90 degrees clockwise
    fn rotate_bitset(bits: u64, size: usize) -> u64 {
        let mut result = 0u64;
        for r in 0..size {
            for c in 0..size {
                let src_idx = r * size + c;
                let dst_idx = c * size + (size - 1 - r);
                if (bits >> src_idx) & 1 == 1 {
                    result |= 1u64 << dst_idx;
                }
            }
        }
        result
    }

    /// Flip bitset horizontally
    fn flip_h_bitset(bits: u64, size: usize) -> u64 {
        let mut result = 0u64;
        for r in 0..size {
            for c in 0..size {
                let src_idx = r * size + c;
                let dst_idx = r * size + (size - 1 - c);
                if (bits >> src_idx) & 1 == 1 {
                    result |= 1u64 << dst_idx;
                }
            }
        }
        result
    }
}

/// Build adjacency map in parallel by dividing work among threads
fn build_adjacency_parallel(
    all_states: &[Board],
    num_threads: usize,
) -> HashMap<String, Vec<String>> {
    let chunk_size = (all_states.len() + num_threads - 1) / num_threads;
    let mut handles = vec![];

    for thread_id in 0..num_threads {
        let start = thread_id * chunk_size;
        let end = ((thread_id + 1) * chunk_size).min(all_states.len());

        if start >= all_states.len() {
            break;
        }

        let chunk: Vec<Board> = all_states[start..end].to_vec();

        let handle = thread::spawn(move || {
            let mut local_adj = HashMap::new();

            for board in chunk {
                let board_id = board.get_matriz_str();

                // Get canonical neighbors
                let neighbors: Vec<String> = board
                    .find_children()
                    .iter()
                    .map(|b| b.canonical_form())
                    .collect::<HashSet<_>>() // Remove duplicates
                    .into_iter()
                    .collect();

                local_adj.insert(board_id, neighbors);
            }

            println!("Thread {} processed {} states", thread_id, local_adj.len());
            local_adj
        });

        handles.push(handle);
    }

    let mut adjacency = HashMap::new();
    for handle in handles {
        let local_adj = handle.join().unwrap();
        adjacency.extend(local_adj);
    }

    adjacency
}

/// Export adjacency map to JSON file (human-readable with pretty printing)
fn export_to_json_human(
    adjacency: &HashMap<String, Vec<String>>,
    filename: &str,
) -> std::io::Result<()> {
    use std::fs::File;
    use std::io::Write;

    let json = serde_json::to_string_pretty(adjacency)?;
    let mut file = File::create(filename)?;
    file.write_all(json.as_bytes())?;

    Ok(())
}

/// Export adjacency map to JSON file (compact format for programs)
fn export_to_json_compact(
    adjacency: &HashMap<String, Vec<String>>,
    filename: &str,
) -> std::io::Result<()> {
    use std::fs::File;
    use std::io::Write;

    let json = serde_json::to_string(adjacency)?; // No pretty printing
    let mut file = File::create(filename)?;
    file.write_all(json.as_bytes())?;

    Ok(())
}

#[derive(Serialize)]
struct GraphExport {
    nodes: Vec<NodeData>,
    edges: Vec<EdgeData>,
}

#[derive(Serialize)]
struct NodeData {
    id: String,
    label: String,
}

#[derive(Serialize)]
struct EdgeData {
    from: String,
    to: String,
}

/// Export in a format suitable for visualization tools
fn export_graph_format(
    adjacency: &HashMap<String, Vec<String>>,
    filename: &str,
) -> std::io::Result<()> {
    use std::fs::File;
    use std::io::Write;

    let mut nodes = Vec::new();
    let mut edges = HashSet::new(); // Use HashSet to avoid duplicate edges

    for (state_id, neighbors) in adjacency {
        nodes.push(NodeData {
            id: state_id.clone(),
            label: state_id.clone(),
        });

        for neighbor_id in neighbors {
            // Add edge (normalized to avoid duplicates)
            let edge = if state_id < neighbor_id {
                (state_id.clone(), neighbor_id.clone())
            } else {
                (neighbor_id.clone(), state_id.clone())
            };
            edges.insert(edge);
        }
    }

    let edge_list: Vec<EdgeData> = edges
        .into_iter()
        .map(|(from, to)| EdgeData { from, to })
        .collect();

    let graph = GraphExport {
        nodes,
        edges: edge_list,
    };
    let json = serde_json::to_string_pretty(&graph)?;
    let mut file = File::create(filename)?;
    file.write_all(json.as_bytes())?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transpose() {
        let mut board = Board::new(3);
        board.matriz[0][1] = true;
        board.matriz[1][2] = true;

        let transposed = board.transpose();
        assert_eq!(transposed.matriz[1][0], true);
        assert_eq!(transposed.matriz[2][1], true);
    }

    #[test]
    fn test_rotate_90() {
        let mut board = Board::new(2);
        board.matriz[0][0] = true;

        let rotated = board.rotate_90();
        assert_eq!(rotated.matriz[0][1], true);
    }

    #[test]
    fn test_flip_horizontal() {
        let mut board = Board::new(2);
        board.matriz[0][0] = true;

        let flipped = board.flip_horizontal();
        assert_eq!(flipped.matriz[0][1], true);
    }

    #[test]
    fn test_canonical_form() {
        let mut board1 = Board::new(2);
        board1.matriz[0][0] = true;

        let mut board2 = Board::new(2);
        board2.matriz[0][1] = true;

        // These are rotations of each other
        assert_eq!(board1.canonical_form(), board2.rotate_90().canonical_form());
    }

    #[test]
    fn test_symmetry_reduction() {
        let board = Board::new(3);
        let with_symmetry = board.generate_all_states_with_symmetry();
        let without_symmetry = board.generate_all_states();

        println!("Without symmetry: {}", without_symmetry.len());
        println!("With symmetry: {}", with_symmetry.len());

        // Should have fewer states with symmetry reduction
        assert!(with_symmetry.len() <= without_symmetry.len());
    }

    #[test]
    fn test_generate_all_states_2x2() {
        let board = Board::new(2);
        let states = board.generate_all_states();

        assert!(states.len() > 0);
        assert!(states.len() <= 16);
        assert!(states.iter().any(|s| s.get_matriz_str() == "0000"));
    }

    #[test]
    fn test_build_adjacency_parallel() {
        let board = Board::new(2);
        let all_states = board.generate_all_states();
        let adjacency = build_adjacency_parallel(&all_states, 2);

        assert_eq!(adjacency.len(), all_states.len());

        for neighbors in adjacency.values() {
            assert!(neighbors.len() > 0);
        }
    }

    #[test]
    fn it_works() {
        assert!(true);
    }

    #[test]
    fn test_game_state_creation() {
        let state = Board::new(2);
        assert_eq!(state.size, 2);
        assert_eq!(state.get_matriz_str(), "0000");
    }

    #[test]
    fn test_print_game() {
        let state = Board::new(2);
        let output = state.print_game("💡", "⬛", " ");
        assert!(output.contains("⬛"));
    }

    #[test]
    fn test_make_move_center_2x2() {
        let board = Board::new(2);
        let result = board.make_move(0, 0).unwrap();
        assert_eq!(result.get_matriz_str(), "1110");
    }

    #[test]
    fn test_make_move_toggle_back() {
        let board = Board::new(2);
        let after_move = board.make_move(0, 0).unwrap();
        let back_to_start = after_move.make_move(0, 0).unwrap();
        assert_eq!(board, back_to_start);
    }

    #[test]
    fn test_board_clone_independence() {
        let board1 = Board::new(2);
        let board2 = board1.make_move(0, 0).unwrap();
        assert_eq!(board1.get_matriz_str(), "0000");
        assert_eq!(board2.get_matriz_str(), "1110");
    }
}
