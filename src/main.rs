#![feature(portable_simd)]

use bitsvec::BitVecSimd;
use rand::distr::{Distribution, Uniform};
use rand::SeedableRng;
use rayon::prelude::*;
use std::simd::*;
use std::time::Instant;

type BitVec = BitVecSimd<[u64x2; 500], 2>;

/// Undirected graph.
pub struct VecGraph {
    // edges[source][target] <==> (source, target) in edges
    edges: Vec<BitVec>,
}

impl VecGraph {
    pub fn empty(node_count: usize) -> Self {
        Self {
            edges: (0..node_count).map(|_| BitVec::zeros(node_count)).collect(),
        }
    }

    pub fn from_edges(node_count: usize, edges: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let mut this = Self::empty(node_count);
        for (source, target) in edges {
            this.add_edge(source, target);
        }
        this
    }

    pub fn cyclic(node_count: usize) -> Self {
        let mut this = Self::empty(node_count);
        for source in 0..node_count {
            this.add_edge(source, (source + 1) % node_count);
        }
        this
    }

    pub fn random_simple(rng: &mut dyn rand::Rng, node_count: usize, edge_count: usize) -> Self {
        let mut this = Self::empty(node_count);
        this.add_random_simple_edges(rng, edge_count);
        this
    }

    fn add_random_simple_edges(&mut self, rng: &mut dyn rand::Rng, mut edge_count: usize) {
        let distribution = Uniform::new(0, self.len()).unwrap();
        'outer: while edge_count > 0 {
            'inner: loop {
                let source = distribution.sample(rng);
                let target = distribution.sample(rng);
                if source == target || self.has_edge(source, target) {
                    continue 'inner;
                }
                self.add_edge(source, target);
                edge_count -= 1;
                continue 'outer;
            }
        }
    }

    pub fn add_edge(&mut self, source: usize, target: usize) {
        self.edges[source].set(target, true);
        self.edges[target].set(source, true);
    }

    pub fn remove_edge(&mut self, source: usize, target: usize) {
        self.edges[source].set(target, false);
        self.edges[target].set(source, false);
    }

    pub fn has_edge(&self, source: usize, target: usize) -> bool {
        self.edges[source][target]
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.edges.len()
    }

    pub fn count_edges(&self) -> usize {
        self.edges.par_iter().map(|vec| vec.count_ones()).sum()
    }

    fn empty_vec(&self) -> BitVec {
        BitVec::zeros(self.len())
    }

    fn vec_from_index(&self, node: usize) -> BitVec {
        let mut vec = self.empty_vec();
        vec.set(node, true);
        vec
    }

    fn zero_matrix(&self) -> Vec<BitVec> {
        (0..self.len()).map(|_| self.empty_vec()).collect()
    }

    fn identity_matrix(&self) -> Vec<BitVec> {
        (0..self.len())
            .map(|index| self.vec_from_index(index))
            .collect()
    }

    fn inverse(matrix: &Vec<BitVec>) -> Vec<BitVec> {
        matrix.iter().map(BitVec::inverse).collect()
    }

    /// performs 'out = (matrix * self.edges)' with OR for addition and AND for multiplication
    fn multiply_with_edges(&self, matrix: &Vec<BitVec>, out: &mut Vec<BitVec>) {
        /*let mut product_buffer = self.empty_vec();
        // This makes use of the fact that Self is undirected, hence self.edges is symmetric.
        for i in 0..self.len() {
            for j in 0..self.len() {
                // out[i][j] <- OR_k (matrix[i][k] && self.edges[k][j])
                // because of symmetry:
                // out[i][j] <- OR_k (matrix[i][k] && self.edges[j][k])
                matrix[i].and_into_buffer(&self.edges[j], &mut product_buffer);
                out[i].set(j, product_buffer.any());
            }
        }*/

        // This makes use of the fact that Self is undirected, hence self.edges is symmetric.
        for i in 0..self.len() {
            for j in 0..self.len() {
                // out[i][j] <- OR_k (matrix[i][k] && self.edges[k][j])
                // because of symmetry:
                // out[i][j] <- OR_k (matrix[i][k] && self.edges[j][k])
                out[i].set(j, matrix[i].and_is_non_zero(&self.edges[j]));
            }
        }
    }

    fn multiply_components(matrix: &mut Vec<BitVec>, filter: &Vec<BitVec>) {
        for (row, filter_row) in matrix.iter_mut().zip(filter) {
            row.and_inplace(filter_row);
        }
    }

    fn xor_components(matrix: &mut Vec<BitVec>, filter: &Vec<BitVec>) {
        for (row, filter_row) in matrix.iter_mut().zip(filter) {
            row.xor_inplace(filter_row);
        }
    }

    fn count_ones(matrix: &Vec<BitVec>) -> usize {
        matrix.iter().map(|row| row.count_ones()).sum()
    }

    fn targets(&self, source: usize) -> &BitVec {
        &self.edges[source]
    }

    /// For each source in `front`, each target of that source is added to `out`.
    fn advance_front(&self, front: &BitVec, out: &mut BitVec) {
        // this is basically matrix multiplication (but with and/or instead of times/plus)
        let mut source_element_offset = 0;
        for source_item in front.storage() {
            for mut source_element in source_item.to_array() {
                let mut source_element_bit = 0;
                while source_element != 0 {
                    if source_element & 1 == 1 {
                        let source = source_element_offset + source_element_bit;
                        *out |= self.targets(source);
                    }
                    source_element_bit += 1;
                    source_element >>= 1;
                }
                source_element_offset += size_of_val(&source_element) * 8;
            }
        }
    }

    pub fn count_single_source_shortest_paths(&self, source: usize, counts: &mut Vec<usize>) {
        counts[0] += 1;
        counts[1] += self.targets(source).count_ones();
        let mut last_level = self.targets(source).clone();
        let mut not_seen = !last_level.clone();
        not_seen.set(source, false);
        let mut next_level = self.empty_vec();
        for level in 2..self.len() {
            self.advance_front(&last_level, &mut next_level);
            next_level &= &not_seen;
            not_seen ^= &next_level;
            let targets_reached = next_level.count_ones();
            if targets_reached == 0 {
                break;
            }
            counts[level] += targets_reached;
            core::mem::swap(&mut last_level, &mut next_level);
        }
    }

    pub fn count_all_pairs_shortest_paths(&self) -> Vec<usize> {
        (0..self.len())
            .into_par_iter()
            .map(|node| {
                let mut counts = vec![0; self.len()];
                self.count_single_source_shortest_paths(node, &mut counts);
                counts
            })
            .reduce(
                || vec![0; self.len()],
                |a, b| {
                    a.into_par_iter()
                        .zip(b.into_par_iter())
                        .map(|(a, b)| a + b)
                        .collect()
                },
            )
    }

    pub fn count_all_pairs_shortest_paths_slower(&self, counts: &mut Vec<usize>) {
        let mut level = 0;
        let mut last_fronts = self.identity_matrix();
        let mut next_fronts = self.zero_matrix();
        let mut not_seen = Self::inverse(&last_fronts);
        loop {
            let ones = Self::count_ones(&last_fronts);
            if ones == 0 {
                break;
            }
            counts[level] += ones;
            self.multiply_with_edges(&last_fronts, &mut next_fronts);
            Self::multiply_components(&mut next_fronts, &not_seen);
            Self::xor_components(&mut not_seen, &next_fronts);
            // next_fronts becomes last_fronts
            // last_fronts becomes next_fronts (which is overridden next iteration before being read)
            core::mem::swap(&mut next_fronts, &mut last_fronts);
            level += 1;
        }
    }
}

fn main() {
    let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
    let node_count = 6400;
    let edges_per_node = 10;
    let graph = VecGraph::random_simple(&mut rng, node_count, node_count * edges_per_node);
    // let graph = VecGraph::cyclic(node_count);
    let start = Instant::now();
    let counts = graph.count_all_pairs_shortest_paths();
    let duration = start.elapsed();
    // [6400, 128000, 2467284, 26458400, 11899786, 130]
    // println!("{:?}", counts.iter().take_while(|count| **count > 0).collect::<Vec<_>>());
    println!(
        "{:?} average shortest path length",
        counts
            .iter()
            .enumerate()
            .map(|(i, c)| i * *c)
            .sum::<usize>() as f32
            / (node_count
            * node_count) as f32,
    );
    println!(
        "{:?}/{:?} pairs connected",
        counts.iter().sum::<usize>(),
        node_count * node_count,
    );
    println!("took {:?}", duration);
}
