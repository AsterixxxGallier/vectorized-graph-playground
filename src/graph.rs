use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::simd::u64x2;
use bitsvec::BitVecSimd;
use rand::Rng;
use rand::distr::{Distribution, Uniform};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator};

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

    pub fn edges(&self) -> impl Iterator<Item = (usize, usize)> {
        (0..self.len()).flat_map(|source| {
            self.iter_targets(source)
                .map(move |target| (source, target))
        })
    }

    pub fn count_edges(&self) -> usize {
        self.edges.par_iter().map(|vec| vec.count_ones()).sum()
    }

    pub fn iter_targets(&self, source: usize) -> impl Iterator<Item = usize> {
        self.targets(source).iter_ones_sparse()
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

    pub fn count_all_pairs_shortest_paths(&self) -> Vec<usize> {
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