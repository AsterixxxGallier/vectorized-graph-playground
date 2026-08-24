use serde::Deserialize;
use std::path::Path;
use serde::de::DeserializeOwned;

#[derive(Debug, Deserialize, Copy, Clone)]
pub struct Node {
    pub id: u32,
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Deserialize, Copy, Clone)]
pub struct Edge {
    pub first_node: u32,
    pub second_node: u32,
}

pub fn read_csv<T: DeserializeOwned>(path: impl AsRef<Path>) -> Vec<T> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_path(path)
        .unwrap();
    reader.deserialize().map(|result| result.unwrap()).collect()
}
