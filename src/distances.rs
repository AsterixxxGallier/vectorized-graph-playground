use std::collections::HashMap;
use crate::data::Node;

pub struct Distances {
    locations: HashMap<u32, (f64, f64)>,
}

impl Distances {
    pub fn from_nodes(nodes: impl IntoIterator<Item = Node>) -> Self {
        Self {
            locations: nodes.into_iter().map(|node| (node.id, (node.x, node.y))).collect(),
        }
    }
    
    pub fn distance_squared(&self, first: u32, second: u32) -> f64 {
        let (x1, y1) = *self.locations.get(&first).unwrap();
        let (x2, y2) = *self.locations.get(&second).unwrap();
        let dx = x2 - x1;
        let dy = y2 - y1;
        dx * dx + dy * dy
    }
}
