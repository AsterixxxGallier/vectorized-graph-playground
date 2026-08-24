#![feature(portable_simd)]
#![allow(unused)]

use crate::data::{read_csv, Edge, Node};
use crate::distances::Distances;
use crate::node_ids::NodeIds;
use bitsvec::BitVecSimd;
use rand::distr::{Distribution, Uniform};
use rayon::prelude::*;
use std::collections::HashSet;
use std::simd::*;
use std::time::Instant;

mod data;
mod distances;
mod node_ids;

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

    fn full_vec(&self) -> BitVec {
        BitVec::ones(self.len())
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

    fn count_ones(matrix: &Vec<BitVec>) -> usize {
        matrix.par_iter().map(|row| row.count_ones()).sum()
    }

    fn targets(&self, source: usize) -> &BitVec {
        &self.edges[source]
    }

    /// For each source in `front`, each target of that source is added to `out`.
    fn advance_front(&self, front: &BitVec, out: &mut BitVec) {
        // this is basically matrix multiplication (but with and/or instead of times/plus)
        for source in front.iter_ones_dense() {
            *out |= self.targets(source);
        }
    }

    pub fn connected_components(&self) -> Vec<Vec<usize>> {
        let mut components = Vec::new();
        let mut not_seen = self.full_vec();
        loop {
            let seed = not_seen.iter_ones_sparse().next();
            if let Some(seed) = seed {
                let mut last_front = self.vec_from_index(seed);
                let mut next_front = self.empty_vec();
                let mut component = last_front.clone();
                while last_front.any() {
                    self.advance_front(&last_front, &mut next_front);
                    next_front.and_inplace(&not_seen);
                    not_seen.xor_inplace(&next_front);
                    component.or_inplace(&next_front);
                    core::mem::swap(&mut next_front, &mut last_front);
                    next_front.set_all_false();
                }
                components.push(component.iter_ones_dense().collect());
                not_seen.and_inplace(&!component);
            } else {
                break;
            }
        }
        components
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

    pub fn count_all_pairs_shortest_paths_faster(&self) -> Vec<usize> {
        let edge_lists = (0..self.len())
            .into_par_iter()
            .map(|source| self.targets(source).iter_ones_sparse().collect::<Vec<_>>())
            .collect::<Vec<_>>();

        let mut counts = Vec::new();
        let mut last_fronts = self.identity_matrix();
        let mut next_fronts = self.zero_matrix();
        let mut not_seen = Self::inverse(&last_fronts);
        loop {
            let ones = Self::count_ones(&last_fronts);
            if ones == 0 {
                break;
            }
            counts.push(ones);
            next_fronts
                .par_iter_mut()
                .enumerate()
                .for_each(|(source, next_front)| {
                    for &target in &edge_lists[source] {
                        *next_front |= &last_fronts[target];
                    }
                    next_front.and_inplace(&not_seen[source]);
                });
            not_seen
                .par_iter_mut()
                .enumerate()
                .for_each(|(index, row)| {
                    row.xor_inplace(&next_fronts[index]);
                });
            // next_fronts becomes last_fronts
            // last_fronts becomes next_fronts (which is overridden next iteration before being read)
            core::mem::swap(&mut next_fronts, &mut last_fronts);
        }
        counts
    }
}

fn main() {
    println!("reading csv files");
    let node_locations: Vec<Node> = read_csv("data/nodes.csv");
    let edges: Vec<Edge> = read_csv("data/edges.csv");

    println!("processing nodes");
    let nodes: HashSet<u32> = edges
        .iter()
        .flat_map(|edge| [edge.first_node, edge.second_node])
        .collect();
    let node_count = nodes.len();
    dbg!(node_count);
    let node_ids = NodeIds::from(nodes.iter().copied());
    let distances = Distances::from_nodes(node_locations);

    println!("creating graph");
    let graph = VecGraph::from_edges(
        node_count,
        edges.iter().map(|edge| {
            (
                node_ids.index_of(edge.first_node).unwrap(),
                node_ids.index_of(edge.second_node).unwrap(),
            )
        }),
    );

    println!("finding connected components");
    let connected_components = graph.connected_components();
    let big_connected_component = connected_components
        .into_iter()
        .max_by_key(|component| component.len())
        .unwrap();

    println!("creating graph from biggest component");
    let node_count = big_connected_component.len();
    let node_ids = NodeIds::from(
        big_connected_component
            .into_iter()
            .map(|index| node_ids.id_of(index).unwrap()),
    );
    let graph = VecGraph::from_edges(
        node_count,
        edges
            .into_iter()
            .filter_map(|edge| {
                Some((
                    node_ids.index_of(edge.first_node)?,
                    node_ids.index_of(edge.second_node)?,
                ))
            }),
    );

    println!("computing");
    let start = Instant::now();
    let counts = graph.count_all_pairs_shortest_paths_faster();
    let duration = start.elapsed();
    // [6400, 128000, 2467284, 26458400, 11899786, 130]
    println!(
        "{:?}",
        counts
            .iter()
            .take_while(|count| **count > 0)
            .collect::<Vec<_>>()
    );
    println!(
        "{:?} average shortest path length",
        counts
            .iter()
            .enumerate()
            .map(|(i, c)| i * *c)
            .sum::<usize>() as f32
            / (node_count * node_count) as f32,
    );
    println!(
        "{:?}/{:?} pairs connected",
        counts.iter().sum::<usize>(),
        node_count * node_count,
    );
    println!("took {:?}", duration);
}
