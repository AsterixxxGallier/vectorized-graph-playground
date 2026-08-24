#![feature(portable_simd)]
#![allow(unused)]

use crate::data::{read_csv, Edge, Node};
use crate::distances::Distances;
use crate::node_ids::NodeIds;
use bitsvec::BitVecSimd;
use rand::distr::{Distribution, Uniform};
use rand::prelude::IndexedRandom;
use rand::rngs::SmallRng;
use rand::{Rng, RngExt, SeedableRng};
use rand_distr::weighted::WeightedTreeIndex;
use rayon::prelude::*;
use std::collections::HashSet;
use std::ops::RangeBounds;
use std::simd::*;
use std::time::Instant;

mod data;
mod distances;
mod node_ids;

type BitVec = BitVecSimd<[u64x2; 500], 2>;

/// Undirected graph.
#[derive(Clone)]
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

    pub fn iter_targets(&self, source: usize) -> impl Iterator<Item = usize> {
        self.targets(source).iter_ones_dense()
    }

    pub fn degree(&self, source: usize) -> usize {
        self.targets(source).count_ones()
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

    pub fn path_exists(&self, source: usize, target: usize) -> bool {
        let mut not_seen = self.full_vec();
        let mut last_front = self.vec_from_index(source);
        let mut next_front = self.empty_vec();
        while last_front.any() {
            if last_front[target] {
                return true;
            }
            self.advance_front(&last_front, &mut next_front);
            next_front.and_inplace(&not_seen);
            not_seen.xor_inplace(&next_front);
            core::mem::swap(&mut next_front, &mut last_front);
            next_front.set_all_false();
        }
        false
    }

    pub fn is_connected(&self) -> bool {
        let seed = 0;
        let mut not_seen = self.full_vec();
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
        component.all()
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

fn goldilocks_neighbours(
    node_ids: &NodeIds,
    distances: &Distances,
    min_distance: f64,
    max_distance: f64,
) -> Vec<Vec<usize>> {
    let min_distance_squared = min_distance * min_distance;
    let max_distance_squared = max_distance * max_distance;
    (0..node_ids.len())
        .into_par_iter()
        .map(|source| {
            (0..node_ids.len())
                .filter(|&target| {
                    if source == target {
                        return false;
                    }
                    let source_id = node_ids.id_of(source).unwrap();
                    let target_id = node_ids.id_of(target).unwrap();
                    let distance_squared = distances.distance_squared(source_id, target_id);
                    min_distance_squared <= distance_squared
                        && distance_squared <= max_distance_squared
                })
                .collect()
        })
        .collect()
}

fn rewire(
    graph: &mut VecGraph,
    goldilocks_neighbours: &Vec<Vec<usize>>,
    rewiring_count: usize,
    rng: &mut impl Rng,
) {
    let mut neighbours: Vec<Vec<usize>> = (0..graph.len())
        .map(|source| graph.iter_targets(source).collect())
        .collect();
    let mut degree_distribution = WeightedTreeIndex::new(neighbours.iter().map(Vec::len)).unwrap();
    for _ in 0..rewiring_count {
        let mut source;
        let mut target;
        loop {
            source = degree_distribution.sample(rng);
            target = *neighbours[source].choose(rng).unwrap();
            if goldilocks_neighbours[source]
                .iter()
                .any(|&new_target| !graph.has_edge(source, new_target))
            {
                graph.remove_edge(source, target);
                let still_connected = graph.path_exists(source, target);
                if !still_connected {
                    graph.add_edge(source, target);
                    continue;
                }

                let source_neighbours = &mut neighbours[source];
                let target_index = source_neighbours.binary_search(&target).unwrap();
                source_neighbours.remove(target_index);
                degree_distribution.update(source, source_neighbours.len());

                let target_neighbours = &mut neighbours[target];
                // assert!(target_neighbours.is_sorted(), "rem: {target_neighbours:?}");
                let source_index = target_neighbours.binary_search(&source).unwrap();
                target_neighbours.remove(source_index);
                // assert!(target_neighbours.is_sorted(), "after_rem: {target_neighbours:?}");
                degree_distribution.update(target, target_neighbours.len());
                break;
            }
        }

        let mut new_target;
        loop {
            new_target = *goldilocks_neighbours[source].choose(rng).unwrap();
            if new_target != target && !graph.has_edge(source, new_target) {
                break;
            }
        }
        graph.add_edge(source, new_target);

        let source_neighbours = &mut neighbours[source];
        let new_target_index = source_neighbours.binary_search(&new_target).unwrap_err();
        source_neighbours.insert(new_target_index, new_target);
        degree_distribution.update(source, source_neighbours.len());

        let new_target_neighbours = &mut neighbours[new_target];
        // assert!(new_target_neighbours.is_sorted(), "ins: {new_target_neighbours:?}");
        let source_index = new_target_neighbours.binary_search(&source).unwrap_err();
        new_target_neighbours.insert(source_index, source);
        // assert!(new_target_neighbours.is_sorted(), "after_ins: {new_target_neighbours:?}");
        degree_distribution.update(new_target, new_target_neighbours.len());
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
        edges.into_iter().filter_map(|edge| {
            Some((
                node_ids.index_of(edge.first_node)?,
                node_ids.index_of(edge.second_node)?,
            ))
        }),
    );

    println!("calculating goldilocks neighbours");
    let min_distance = 0.0;
    let max_distance = f64::INFINITY;
    let goldilocks_neighbours =
        goldilocks_neighbours(&node_ids, &distances, min_distance, max_distance);

    let mut rng = SmallRng::seed_from_u64(0);
    // let mut rng = rand::make_rng::<SmallRng>();
    let rewiring_probability = 0.1;
    let rewiring_count = (graph.count_edges() as f64 * rewiring_probability) as usize;
    for _ in 0..100 {
        let start = Instant::now();
        let mut graph_clone = graph.clone();
        println!("rewiring with probability {rewiring_probability}");
        rewire(
            &mut graph_clone,
            &goldilocks_neighbours,
            rewiring_count,
            &mut rng,
        );

        let duration = start.elapsed();
        println!("took {:?}", duration);
        println!("computing");
        let start = Instant::now();
        let counts = graph_clone.count_all_pairs_shortest_paths_faster();
        let duration = start.elapsed();
        // println!(
        //     "{:?}",
        //     counts
        //         .iter()
        //         .take_while(|count| **count > 0)
        //         .collect::<Vec<_>>()
        // );
        println!(
            "{:?} average shortest path length",
            counts
                .iter()
                .enumerate()
                .map(|(i, c)| i * *c)
                .sum::<usize>() as f32
                / (node_count * node_count) as f32,
        );
        // println!(
        //     "{:?}/{:?} pairs connected",
        //     counts.iter().sum::<usize>(),
        //     node_count * node_count,
        // );
        println!("took {:?}", duration);
    }
}
