//! Undirected graphs as adjacency arrays.

use flate2::read::GzDecoder;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Error, ErrorKind, Read, Result, Write};
use std::path::Path;

/// Starts a saved graph. The number is the format's version.
const SIGNATURE: [u8; 8] = *b"hbgraph1";

/// An undirected graph.
#[derive(Debug, PartialEq)]
pub struct Graph {
    /// What each node was called where the graph came from.
    pub ids: Vec<u32>,
    /// Where each node's neighbours start in `targets`, and the end of the last.
    pub offsets: Vec<u64>,
    /// Neighbours, ascending. Every edge is here twice.
    pub targets: Vec<u32>,
    /// Nodes in each node's component.
    pub component_size: Vec<u32>,
}

impl Graph {
    /// How many nodes there are.
    pub fn n_nodes(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The nodes next to one, ascending.
    pub fn neighbors(&self, node: usize) -> &[u32] {
        &self.targets[self.offsets[node] as usize..self.offsets[node + 1] as usize]
    }

    /// How many nodes are next to one.
    pub fn degree(&self, node: usize) -> usize {
        self.neighbors(node).len()
    }

    /// From pairs of nodes below `n`, either way round, repeated or not. Loops are dropped.
    pub fn from_edges(n: usize, edges: &[(u32, u32)]) -> Self {
        let mut arcs: Vec<(u32, u32)> =
            edges.par_iter().filter(|(a, b)| a != b).flat_map_iter(|&(a, b)| [(a, b), (b, a)]).collect();
        arcs.par_sort_unstable();
        arcs.dedup();
        let mut offsets = vec![0u64; n + 1];
        for &(from, _) in &arcs {
            offsets[from as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let targets: Vec<u32> = arcs.into_par_iter().map(|(_, to)| to).collect();
        let component_size = component_sizes(&offsets, &targets);
        Graph { ids: (0..n as u32).collect(), offsets, targets, component_size }
    }

    /// Read an edge list: a pair of numbers a line, in text that may be gzipped, as from SNAP.
    /// Other lines are left out. Nodes are renumbered in the order of their ids.
    pub fn from_edge_list(path: &Path) -> Result<Self> {
        let mut edges = Vec::new();
        for line in open(path)?.split(b'\n') {
            if let Some(edge) = parse(&line?) {
                edges.push(edge);
            }
        }
        let mut ids: Vec<u32> = edges.par_iter().flat_map_iter(|&(a, b)| [a, b]).collect();
        ids.par_sort_unstable();
        ids.dedup();
        let number = |id| ids.binary_search(&id).expect("every id is in the list") as u32;
        edges.par_iter_mut().for_each(|(a, b)| (*a, *b) = (number(*a), number(*b)));
        let graph = Self::from_edges(ids.len(), &edges);
        Ok(Graph { ids, ..graph })
    }

    /// Save it in a format that `load` reads much faster than an edge list.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(&SIGNATURE)?;
        file.write_all(bytemuck::bytes_of(&[self.n_nodes() as u64, self.targets.len() as u64]))?;
        file.write_all(bytemuck::cast_slice(&self.ids))?;
        file.write_all(bytemuck::cast_slice(&self.offsets))?;
        file.write_all(bytemuck::cast_slice(&self.targets))?;
        file.write_all(bytemuck::cast_slice(&self.component_size))
    }

    /// Read what `save` wrote.
    pub fn load(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        check_signature(&mut file)?;
        let mut sizes = [0u64; 2];
        file.read_exact(bytemuck::bytes_of_mut(&mut sizes))?;
        let (n, arcs) = (sizes[0] as usize, sizes[1] as usize);
        Ok(Graph {
            ids: read_numbers(&mut file, n)?,
            offsets: read_numbers(&mut file, n + 1)?,
            targets: read_numbers(&mut file, arcs)?,
            component_size: read_numbers(&mut file, n)?,
        })
    }
}

fn check_signature(file: &mut File) -> Result<()> {
    let mut signature = [0; SIGNATURE.len()];
    file.read_exact(&mut signature)?;
    if signature == SIGNATURE {
        Ok(())
    } else {
        Err(Error::new(ErrorKind::InvalidData, "not a graph saved by this version"))
    }
}

fn read_numbers<T: bytemuck::Pod>(file: &mut File, count: usize) -> Result<Vec<T>> {
    let mut numbers = vec![T::zeroed(); count];
    file.read_exact(bytemuck::cast_slice_mut(&mut numbers))?;
    Ok(numbers)
}

/// The file's text, unzipped if it's gzipped.
fn open(path: &Path) -> Result<Box<dyn BufRead>> {
    let mut file = BufReader::with_capacity(1 << 20, File::open(path)?);
    let gzipped = file.fill_buf()?.starts_with(&[0x1f, 0x8b]);
    Ok(if gzipped { Box::new(BufReader::with_capacity(1 << 20, GzDecoder::new(file))) } else { Box::new(file) })
}

/// Two numbers on a line, or None for a comment.
fn parse(line: &[u8]) -> Option<(u32, u32)> {
    if line.first().is_none_or(|c| !c.is_ascii_digit()) {
        return None;
    }
    let mut numbers = line.split(|c| !c.is_ascii_digit()).filter(|word| !word.is_empty());
    let mut next = || numbers.next()?.iter().try_fold(0u32, |n, c| n.checked_mul(10)?.checked_add((c - b'0') as u32));
    Some((next()?, next()?))
}

fn component_sizes(offsets: &[u64], targets: &[u32]) -> Vec<u32> {
    const NONE: u32 = u32::MAX;
    let n = offsets.len() - 1;
    let (mut component, mut sizes, mut queue) = (vec![NONE; n], Vec::new(), Vec::new());
    for root in 0..n {
        if component[root] != NONE {
            continue;
        }
        let id = sizes.len() as u32;
        component[root] = id;
        queue.push(root as u32);
        let mut size = 0;
        while let Some(node) = queue.pop() {
            size += 1;
            for &next in &targets[offsets[node as usize] as usize..offsets[node as usize + 1] as usize] {
                if component[next as usize] == NONE {
                    component[next as usize] = id;
                    queue.push(next);
                }
            }
        }
        sizes.push(size);
    }
    component.into_iter().map(|id| sizes[id as usize]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A file that's gone when the test is.
    struct Temporary(PathBuf);

    impl Temporary {
        fn new(name: &str, contents: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!("hyperball-gpu-{}-{name}", std::process::id()));
            std::fs::write(&path, contents).unwrap();
            Temporary(path)
        }
    }

    impl Drop for Temporary {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    const EDGE_LIST: &str = "# From To\n10 30\n30\t10\n10 10\n30 7\nnonsense\n99 100\n";

    #[test]
    fn edges_go_both_ways_once_each_without_loops() {
        let graph = Graph::from_edges(4, &[(2, 0), (0, 2), (0, 1), (1, 1), (0, 1)]);
        assert_eq!(graph.n_nodes(), 4);
        assert_eq!(graph.neighbors(0), [1, 2]);
        assert_eq!(graph.neighbors(1), [0]);
        assert_eq!(graph.neighbors(2), [0]);
        assert_eq!(graph.degree(3), 0);
    }

    #[test]
    fn components_are_sized() {
        let graph = Graph::from_edges(6, &[(0, 1), (1, 2), (3, 4)]);
        assert_eq!(graph.component_size, [3, 3, 3, 2, 2, 1]);
    }

    #[test]
    fn an_edge_list_keeps_its_ids() {
        let file = Temporary::new("ids.txt", EDGE_LIST.as_bytes());
        let graph = Graph::from_edge_list(&file.0).unwrap();
        assert_eq!(graph.ids, [7, 10, 30, 99, 100]);
        assert_eq!(graph.neighbors(2), [0, 1]); // 30 is next to 7 and 10
        assert_eq!(graph.component_size, [3, 3, 3, 2, 2]);
    }

    #[test]
    fn gzipped_or_not_is_the_same() {
        let mut zipped = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        zipped.write_all(EDGE_LIST.as_bytes()).unwrap();
        let zipped = Temporary::new("zipped.txt.gz", &zipped.finish().unwrap());
        let plain = Temporary::new("plain.txt", EDGE_LIST.as_bytes());
        assert_eq!(Graph::from_edge_list(&zipped.0).unwrap(), Graph::from_edge_list(&plain.0).unwrap());
    }

    #[test]
    fn saving_and_loading_changes_nothing() {
        let graph = Graph::from_edges(5, &[(0, 1), (1, 2), (3, 4)]);
        let file = Temporary::new("saved.graph", b"");
        graph.save(&file.0).unwrap();
        assert_eq!(Graph::load(&file.0).unwrap(), graph);
    }

    #[test]
    fn other_files_are_refused() {
        let file = Temporary::new("other.graph", EDGE_LIST.as_bytes());
        assert_eq!(Graph::load(&file.0).unwrap_err().kind(), ErrorKind::InvalidData);
    }

    #[test]
    fn a_graph_with_no_edges() {
        let graph = Graph::from_edges(2, &[]);
        assert_eq!((graph.n_nodes(), graph.targets.len()), (2, 0));
        assert_eq!(graph.component_size, [1, 1]);
    }

    #[test]
    fn ids_too_big_to_store_are_not_edges() {
        assert_eq!(parse(b"1 4294967295"), Some((1, u32::MAX)));
        assert_eq!(parse(b"1 4294967296"), None);
        assert_eq!(parse(b"1"), None);
        assert_eq!(parse(b""), None);
    }
}
