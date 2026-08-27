#![feature(portable_simd)]

use crate::data::{read_csv, Edge};
use crate::node_ids::NodeIds;
use graph::VecGraph;
use indicatif::{ProgressBar, ProgressStyle};
use rand::rngs::SmallRng;
use rand::seq::index;
use rand::Rng;
use rayon::iter::ParallelIterator;
use rayon::prelude::{IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator};
use std::time::Instant;

mod data;
pub mod graph;
mod node_ids;

fn goldilocks_edges(
    edges: &Vec<Edge>,
    graph: &VecGraph,
    node_ids: &NodeIds,
    min_distance: f64,
    max_distance: f64,
) -> Vec<(usize, usize)> {
    edges
        .iter()
        .filter_map(|edge| {
            let first_index = node_ids.index_of(edge.first_node)?;
            let second_index = node_ids.index_of(edge.second_node)?;
            Some(((first_index, second_index), edge.length))
        })
        .filter(move |&((first_index, second_index), length)| {
            if first_index >= second_index {
                return false;
            }
            if graph.has_edge(first_index, second_index) {
                return false;
            }
            min_distance <= length && length <= max_distance
        })
        .map(|(node_indices, _length)| node_indices)
        .collect()
}

fn rewire(
    graph: &mut VecGraph,
    edges: &Vec<Edge>,
    goldilocks_edges: &Vec<(usize, usize)>,
    node_ids: &NodeIds,
    rewiring_count: usize,
    min_edge_length: f64,
    max_edge_length: f64,
    rng: &mut impl Rng,
) {
    let edges: Vec<(usize, usize)> = edges
        .iter()
        .filter_map(|edge| {
            let first_index = node_ids.index_of(edge.first_node)?;
            let second_index = node_ids.index_of(edge.second_node)?;
            Some(((first_index, second_index), edge.length))
        })
        .filter(|&((first_index, second_index), length)| {
            if first_index >= second_index {
                return false;
            }
            if !graph.has_edge(first_index, second_index) {
                return false;
            }
            if graph.degree(first_index) <= 1 {
                return false;
            }
            if graph.degree(second_index) <= 1 {
                return false;
            }
            min_edge_length <= length && length <= max_edge_length
        })
        .map(|(node_indices, _length)| node_indices)
        .collect();

    let removed_edge_indices = index::sample(rng, edges.len(), rewiring_count);

    for index in removed_edge_indices.iter() {
        let (source, target) = edges[index];
        graph.remove_edge(source, target);
    }

    let added_edge_indices = index::sample(rng, goldilocks_edges.len(), rewiring_count);
    for index in added_edge_indices.iter() {
        let (source, target) = goldilocks_edges[index];
        graph.add_edge(source, target);
    }
}

struct PrefilteringConfig {
    // for pre-filtering
    min_edge_length: f64,
    max_edge_length: f64,
}

struct RewiringConfig {
    // for rewiring
    min_original_edge_length: f64,
    max_original_edge_length: f64,
    rewiring_probability: f64,
}

fn make_graph(edges: &Vec<Edge>, node_ids: &NodeIds, config: &PrefilteringConfig) -> VecGraph {
    let node_count = node_ids.len();

    VecGraph::from_edges(
        node_count,
        edges
            .iter()
            .filter(|edge| {
                config.min_edge_length <= edge.length && edge.length <= config.max_edge_length
            })
            .map(|edge| {
                (
                    node_ids.index_of(edge.first_node).unwrap(),
                    node_ids.index_of(edge.second_node).unwrap(),
                )
            }),
    )
}

fn find_connected_component(node_ids: &NodeIds, graph: &VecGraph) -> (NodeIds, VecGraph) {
    let connected_components = graph.connected_components();
    let big_connected_component = connected_components
        .into_iter()
        .max_by_key(|component| component.len())
        .unwrap();

    let node_count = big_connected_component.len();
    let component_node_ids = NodeIds::from_ids(
        big_connected_component
            .into_iter()
            .map(|index| node_ids.id_of(index).unwrap()),
    );
    let graph = VecGraph::from_edges(
        node_count,
        graph
            .edges()
            .filter_map(|(first_node_index, second_node_index)| {
                let first_node_id = node_ids.id_of(first_node_index).unwrap();
                let second_node_id = node_ids.id_of(second_node_index).unwrap();
                Some((
                    component_node_ids.index_of(first_node_id)?,
                    component_node_ids.index_of(second_node_id)?,
                ))
            }),
    );

    (component_node_ids, graph)
}

fn perform_rewiring(
    edges: &Vec<Edge>,
    node_ids: &NodeIds,
    graph: &VecGraph,
    config: &RewiringConfig,
    goldilocks_edges: &Vec<(usize, usize)>,
) -> (NodeIds, VecGraph) {
    // let mut rng = SmallRng::seed_from_u64(0);
    let mut rng = rand::make_rng::<SmallRng>();
    let rewiring_count = ((graph.count_edges() / 2) as f64 * config.rewiring_probability) as usize;
    let mut graph_clone = graph.clone();
    rewire(
        &mut graph_clone,
        &edges,
        goldilocks_edges,
        node_ids,
        rewiring_count,
        config.min_original_edge_length,
        config.max_original_edge_length,
        &mut rng,
    );

    find_connected_component(node_ids, &graph_clone)
}

#[expect(unused)]
fn index_weighted_average(values: &[usize]) -> f64 {
    let sum: usize = values
        .iter()
        .enumerate()
        .map(|(index, &value)| index * value)
        .sum();
    let count: usize = values.iter().copied().sum();
    sum as f64 / count as f64
}

#[expect(unused)]
fn range_f64(start: f64, end: f64, len: usize) -> impl Iterator<Item = f64> {
    let step = (end - start) / (len - 1) as f64;
    (0..len).map(move |index| start + index as f64 * step)
}

#[expect(unused)]
fn par_range_f64(start: f64, end: f64, len: usize) -> impl IndexedParallelIterator<Item = f64> {
    let step = (end - start) / (len - 1) as f64;
    (0..len)
        .into_par_iter()
        .map(move |index| start + index as f64 * step)
}

fn main() {
    let start = Instant::now();
    let edges: Vec<Edge> = read_csv("./data/edges.csv");
    let node_ids = NodeIds::from_edges(&edges);
    let config = PrefilteringConfig {
        min_edge_length: 0.0,
        max_edge_length: 300.0,
    };
    let graph = make_graph(&edges, &node_ids, &config);
    // graph is about 6 MB
    let (node_ids, graph) = find_connected_component(&node_ids, &graph);
    let distance_thresholds = [1000.0, 2000.0, 5000.0, 10_000.0];
    let rewiring_probabilities = || [
        0.000_01, 0.000_02, 0.000_05, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02,
        0.05, 0.1,
    ].into_par_iter();
    let steps = 13;
    // let rewiring_probabilities = || par_range_f64(-3.75, -1.0, steps).map(|exp| 10.0f64.powf(exp));
    let n_iterations = (0..steps)
        .map(|index| {
            let t = index as f64 / (steps - 1) as f64;
            let t = 1.0 - t;
            let t = t * t;
            let t = 1.0 - t;
            (t * 256.0 + (1.0 - t) * 4.0) as usize
            // if t <= 0.15 {
            //     4096
            // } else {
            //     (t * 64.0 + (1.0 - t) * 4.0) as usize
            // }
        })
        .collect::<Vec<_>>();
    distance_thresholds
        .into_iter()
        .for_each(|distance_threshold| {
            println!("distance threshold: {distance_threshold}");
            let progress_bar = ProgressBar::new(
                n_iterations.iter().sum::<usize>() as u64,
            ).with_style(ProgressStyle::with_template("{wide_bar} {pos}/{len} {eta}").unwrap());
            let goldilocks_edges =
                goldilocks_edges(&edges, &graph, &node_ids, 300.0, distance_threshold);

            let results: Vec<Vec<Vec<usize>>> = rewiring_probabilities()
                .zip(n_iterations.par_iter().copied())
                .map(|(rewiring_probability, n_iterations)| {
                    (0..n_iterations)
                        .into_par_iter()
                        .map(|_| {
                            // println!("iteration {i}, rewiring probability: {rewiring_probability}");
                            let rewiring_config = RewiringConfig {
                                min_original_edge_length: 0.0,
                                max_original_edge_length: 300.0,
                                rewiring_probability,
                            };
                            let (_node_ids, graph) = perform_rewiring(
                                &edges,
                                &node_ids,
                                &graph,
                                &rewiring_config,
                                &goldilocks_edges,
                            );
                            let shortest_path_lengths =
                                graph.count_all_pairs_shortest_paths_sequential();
                            // let average = index_weighted_average(&shortest_path_lengths);
                            // println!("[{i}/{rewiring_probability}] avg: {average}");
                            progress_bar.inc(1);
                            shortest_path_lengths
                        })
                        .collect()
                })
                .collect();
            let file_path = format!("./results/{}k.json", distance_threshold / 1000.0);
            std::fs::write(file_path, json::stringify(results)).unwrap();
        });
    println!("{:?}", rewiring_probabilities().collect::<Vec<_>>());
    dbg!(start.elapsed());
}
