use serde::{Deserialize, Deserializer};
use std::path::Path;
use serde::de::{DeserializeOwned, Error};

#[derive(Debug, Deserialize, Copy, Clone)]
pub struct Node {
    pub _database_date: u64,
    pub database_line: u32,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    #[serde(deserialize_with = "uppercase_bool")]
    pub active: bool,
}

#[derive(Debug, Deserialize, Copy, Clone)]
pub struct Edge {
    pub first_node: u32,
    pub second_node: u32,
    pub length: f64,
}

fn uppercase_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    let string: &str = <&str>::deserialize(deserializer)?;
    match string {
        "True" => Ok(true),
        "False" => Ok(false),
        _ => Err(D::Error::custom("not a boolean")),
    }
}

pub fn read_csv<T: DeserializeOwned>(path: impl AsRef<Path>) -> Vec<T> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_path(path)
        .unwrap();
    reader.deserialize().map(|result| result.unwrap()).collect()
}
