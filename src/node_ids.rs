use std::collections::HashSet;
use indexmap::IndexSet;
use crate::data::Edge;

#[derive(Clone)]
pub struct NodeIds {
    inner: IndexSet<u32>,
}

impl NodeIds {
    pub fn from_edges(edges: &Vec<Edge>) -> Self {
        let nodes: HashSet<u32> = edges
            .iter()
            .flat_map(|edge| [edge.first_node, edge.second_node])
            .collect();
        Self {
            inner: nodes.into_iter().collect(),
        }
    }
    
    pub fn from_ids(nodes: impl Iterator<Item = u32>) -> Self {
        Self {
            inner: nodes.collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn index_of(&self, id: u32) -> Option<usize> {
        self.inner.get_index_of(&id)
    }

    pub fn id_of(&self, index: usize) -> Option<u32> {
        self.inner.get_index(index).copied()
    }
}
