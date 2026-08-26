use indexmap::IndexSet;

#[derive(Clone)]
pub struct NodeIds {
    inner: IndexSet<u32>,
}

impl NodeIds {
    pub fn from(nodes: impl Iterator<Item = u32>) -> Self {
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
