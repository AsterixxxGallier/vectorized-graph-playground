#![feature(portable_simd)]

use std::cmp::Reverse;
use std::io::Write;
use crate::data::{read_csv, Edge, Node};
use crate::distances::Distances;
use crate::node_ids::NodeIds;
use bitsvec::BitVecSimd;
use rand::distr::{Distribution, Uniform};
use rand::rngs::SmallRng;
use rand::Rng;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::simd::*;
use rand::seq::index;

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

    pub fn random_simple(rng: &mut dyn Rng, node_count: usize, edge_count: usize) -> Self {
        let mut this = Self::empty(node_count);
        this.add_random_simple_edges(rng, edge_count);
        this
    }

    fn add_random_simple_edges(&mut self, rng: &mut dyn Rng, mut edge_count: usize) {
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

    pub fn count_all_pairs_shortest_paths_sequential(&self) -> Vec<usize> {
        let edge_lists = (0..self.len())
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
                .iter_mut()
                .enumerate()
                .for_each(|(source, next_front)| {
                    for &target in &edge_lists[source] {
                        *next_front |= &last_fronts[target];
                    }
                    next_front.and_inplace(&not_seen[source]);
                });
            not_seen.iter_mut().enumerate().for_each(|(index, row)| {
                row.xor_inplace(&next_fronts[index]);
            });
            // next_fronts becomes last_fronts
            // last_fronts becomes next_fronts (which is overridden next iteration before being read)
            core::mem::swap(&mut next_fronts, &mut last_fronts);
        }
        counts
    }

    pub fn dump_as_dot(&self, path: impl AsRef<Path>) {
        let file = File::create(path).unwrap();
        let mut writer = BufWriter::new(file);
        writeln!(writer, "graph {{").unwrap();
        for source in 0..self.len() {
            for target in self.iter_targets(source) {
                writeln!(writer, "    {source} -- {target}").unwrap();
            }
        }
        writeln!(writer, "}}").unwrap();
        writer.flush().unwrap();
    }
}

fn goldilocks_edges(
    graph: &VecGraph,
    node_ids: &NodeIds,
    distances: &Distances,
    min_distance: f64,
    max_distance: f64,
) -> Vec<(usize, usize)> {
    let min_distance_squared = min_distance * min_distance;
    let max_distance_squared = max_distance * max_distance;
    (0..node_ids.len())
        .into_iter()
        .flat_map(|source| {
            (0..node_ids.len())
                .filter(move |&target| {
                    if source >= target {
                        return false;
                    }
                    if graph.has_edge(source, target) {
                        return false;
                    }
                    let source_id = node_ids.id_of(source).unwrap();
                    let target_id = node_ids.id_of(target).unwrap();
                    let distance_squared = distances.distance_squared(source_id, target_id);
                    min_distance_squared <= distance_squared
                        && distance_squared <= max_distance_squared
                })
                .map(move |target| (source, target))
        })
        .collect()
}

fn rewire(
    graph: &mut VecGraph,
    goldilocks_edges: &Vec<(usize, usize)>,
    node_ids: &NodeIds,
    distances: &Distances,
    rewiring_count: usize,
    min_edge_length: f64,
    max_edge_length: f64,
    rng: &mut impl Rng,
) {
    let min_edge_length_squared = min_edge_length * min_edge_length;
    let max_edge_length_squared = max_edge_length * max_edge_length;

    let edges: Vec<(usize, usize)> = (0..graph.len())
        .filter(|&source| graph.degree(source) > 1)
        .flat_map(|source| {
            graph
                .iter_targets(source)
                .filter(move |&target| source < target)
                .filter(|&target| {
                    graph.degree(target) > 1
                })
                .filter(move |&target| {
                    let length_squared = distances.distance_squared(
                        node_ids.id_of(source).unwrap(),
                        node_ids.id_of(target).unwrap(),
                    );
                    min_edge_length_squared <= length_squared
                        && length_squared <= max_edge_length_squared
                })
                .map(move |target| (source, target))
        })
        .collect();

    // for attempt_count in 0.. {
    loop {
        let removed_edge_indices = index::sample(rng, edges.len(), rewiring_count);

        for index in removed_edge_indices.iter() {
            let (source, target) = edges[index];
            graph.remove_edge(source, target);
        }

        let mut components = graph.connected_components();
        components.sort_by_key(|nodes| Reverse(nodes.len()));
        let fringe = components[1..].iter().flatten().copied().collect::<HashSet<_>>();
        let mut added_edge_indices;
        let mut attempt_count = 0;
        loop {
            added_edge_indices = index::sample(rng, goldilocks_edges.len(), rewiring_count);
            attempt_count += 1;
            if attempt_count % 1000 == 0 {
                dbg!(attempt_count);
            }
            let mut fringe_clone = fringe.clone();
            for index in added_edge_indices.iter() {
                let (source, target) = goldilocks_edges[index];
                if fringe_clone.contains(&source) && !fringe_clone.contains(&target) {
                    fringe_clone.remove(&source);
                } else if fringe_clone.contains(&target) && fringe_clone.contains(&source) {
                    fringe_clone.remove(&target);
                }
            }
            if fringe_clone.is_empty() {
                break;
            }
        }
        for index in added_edge_indices.iter() {
            let (source, target) = goldilocks_edges[index];
            graph.add_edge(source, target);
        }

        if graph.is_connected() {
           break;
        }

        // if attempt_count % 100 == 0 && attempt_count <= 1000 {
        //     println!("resampling rewires {attempt_count}");
        //     if attempt_count == 1000 {
        //         println!("goldi count:  {}", goldilocks_edges.len());
        //         println!("rewire count: {}", rewiring_count);
        //         println!("{:?}", graph.connected_components().iter().map(Vec::len).collect::<Vec<_>>());
        //         graph.dump_as_dot("graph.dot");
        //     }
        // }

        for index in removed_edge_indices {
            let (source, target) = edges[index];
            graph.add_edge(source, target);
        }

        for index in added_edge_indices {
            let (source, target) = goldilocks_edges[index];
            graph.remove_edge(source, target);
        }

        continue;
    }
}

struct Resources {
    edges: Vec<Edge>,
    node_ids: NodeIds,
    distances: Distances,
}

fn initialize_resources() -> Resources {
    let node_locations: Vec<Node> = read_csv("data/nodes.csv");
    let edges: Vec<Edge> = read_csv("data/edges.csv");

    let nodes: HashSet<u32> = edges
        .iter()
        .flat_map(|edge| [edge.first_node, edge.second_node])
        .collect();
    let node_ids = NodeIds::from(nodes.iter().copied());
    let distances = Distances::from_nodes(node_locations);

    Resources {
        edges,
        node_ids,
        distances,
    }
}

struct PrefilteringConfig {
    // for pre-filtering
    min_edge_length: f64,
    max_edge_length: f64,
}

struct RewiringConfig {
    // for goldilocks
    min_replaced_edge_length: f64,
    max_replaced_edge_length: f64,
    // for rewiring
    min_original_edge_length: f64,
    max_original_edge_length: f64,
    rewiring_probability: f64,
}

fn find_connected_component(
    resources: &Resources,
    config: &PrefilteringConfig,
) -> (NodeIds, VecGraph) {
    let Resources {
        edges,
        node_ids,
        distances,
    } = resources;
    let node_count = node_ids.len();

    let graph = VecGraph::from_edges(
        node_count,
        edges
            .iter()
            .filter(|edge| {
                let length_squared = distances.distance_squared(edge.first_node, edge.second_node);
                let min_edge_length_squared = config.min_edge_length * config.min_edge_length;
                let max_edge_length_squared = config.max_edge_length * config.max_edge_length;
                min_edge_length_squared <= length_squared
                    && length_squared <= max_edge_length_squared
            })
            .map(|edge| {
                (
                    node_ids.index_of(edge.first_node).unwrap(),
                    node_ids.index_of(edge.second_node).unwrap(),
                )
            }),
    );

    let connected_components = graph.connected_components();
    let big_connected_component = connected_components
        .into_iter()
        .max_by_key(|component| component.len())
        .unwrap();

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

    (node_ids, graph)
}

fn perform_rewiring(
    node_ids: &NodeIds,
    distances: &Distances,
    graph: &VecGraph,
    config: &RewiringConfig,
) -> VecGraph {
    let goldilocks_edges = goldilocks_edges(
        graph,
        node_ids,
        distances,
        config.min_replaced_edge_length,
        config.max_replaced_edge_length,
    );

    // let mut rng = SmallRng::seed_from_u64(0);
    let mut rng = rand::make_rng::<SmallRng>();
    let rewiring_count = ((graph.count_edges() / 2) as f64 * config.rewiring_probability) as usize;
    let mut graph_clone = graph.clone();
    rewire(
        &mut graph_clone,
        &goldilocks_edges,
        node_ids,
        distances,
        rewiring_count,
        config.min_original_edge_length,
        config.max_original_edge_length,
        &mut rng,
    );
    assert_eq!(graph.count_edges(), graph_clone.count_edges());

    graph_clone
}

fn main() {
    let resources = initialize_resources();
    let config = PrefilteringConfig {
        min_edge_length: 0.0,
        max_edge_length: f64::INFINITY,
    };
    let (node_ids, rewiring_resources) = find_connected_component(&resources, &config);
    let distance_thresholds = [1000.0, 2000.0, 5000.0, 10_000.0, f64::INFINITY];
    let rewiring_probabilities = [
        0.000_01, 0.000_02, 0.000_05, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02,
        0.05, 0.1,
    ];
    let n_iterations = 16;
    distance_thresholds
        .into_iter()
        .for_each(|distance_threshold| {
            println!("distance threshold: {distance_threshold}");
            let results: Vec<Vec<Vec<usize>>> = (0..n_iterations)
                .into_par_iter()
                .map(|i| {
                    rewiring_probabilities
                        .into_par_iter()
                        .map(|rewiring_probability| {
                            println!("iteration {i}, rewiring probability: {rewiring_probability}");
                            let rewiring_config = RewiringConfig {
                                min_original_edge_length: 0.0,
                                max_original_edge_length: 300.0,
                                min_replaced_edge_length: 300.0,
                                max_replaced_edge_length: distance_threshold,
                                rewiring_probability,
                            };
                            perform_rewiring(
                                &node_ids,
                                &resources.distances,
                                &rewiring_resources,
                                &rewiring_config,
                            )
                        })
                        .map(|graph| {
                            // let shortest_path_lengths = graph.count_all_pairs_shortest_paths_sequential();
                            // let average = shortest_path_lengths
                            //     .iter()
                            //     .enumerate()
                            //     .map(|(length, &count)| length * count)
                            //     .sum::<usize>() as f64
                            //     / (7191.0 * 7191.0);
                            // println!("avg: {average}");
                            // shortest_path_lengths
                            graph.count_all_pairs_shortest_paths_sequential()
                        })
                        .collect()
                })
                .collect();
            let file_path = format!("./results/{}k.json", distance_threshold / 1000.0);
            std::fs::write(file_path, json::stringify(results)).unwrap();
        });
}
