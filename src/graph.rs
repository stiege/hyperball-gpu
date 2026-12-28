//! Graphs as adjacency arrays, undirected or not.

use flate2::read::GzDecoder;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Error, ErrorKind, Read, Result, Write};
use std::path::Path;

/// Starts a saved graph that's undirected.
const UNDIRECTED: [u8; 8] = *b"hbgraph1";
/// And one that's directed.
const DIRECTED: [u8; 8] = *b"hbgraph2";

/// A graph. If it's directed, a node's neighbours are those that link to it, and its centralities
/// are about how near the others are to it, which is what makes a web page important.
#[derive(Debug, PartialEq)]
pub struct Graph {
    /// What each node was called where the graph came from.
    pub ids: Vec<u32>,
    /// Where each node's neighbours start in `targets`, and the end of the last.
    pub offsets: Vec<u64>,
    /// Neighbours, ascending. An undirected graph has every edge here twice.
    pub targets: Vec<u32>,
    /// Nodes in each node's component. Empty if the graph is directed.
    pub component_size: Vec<u32>,
    /// What's known instead if the graph is directed.
    pub core: Option<Core>,
}

/// A well-connected node of a directed graph, and what can reach it and be reached from it.
///
/// Whatever it reaches is also reached by everything that reaches it. So for all those nodes, most
/// of what reaches them is known, which is what the correction needs.
#[derive(Debug, PartialEq)]
pub struct Core {
    /// How many nodes reach it, with itself.
    pub size: u32,
    /// Whether each node reaches it.
    pub reaches: Vec<bool>,
    /// Whether it reaches each node.
    pub reached: Vec<bool>,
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
        let arcs = edges.par_iter().filter(|(a, b)| a != b).flat_map_iter(|&(a, b)| [(a, b), (b, a)]).collect();
        let (offsets, targets) = adjacency(n, arcs);
        let component_size = component_sizes(&offsets, &targets);
        Graph { ids: (0..n as u32).collect(), offsets, targets, component_size, core: None }
    }

    /// A directed graph, from links between nodes below `n`: from the first to the second. Repeated
    /// ones and loops are dropped.
    pub fn from_links(n: usize, links: &[(u32, u32)]) -> Self {
        let (offsets, targets) = adjacency(n, links.par_iter().filter(|(a, b)| a != b).copied().collect());
        Self::from_outward((0..n as u32).collect(), offsets, targets)
    }

    /// A directed graph, from where each node links to: for node i, `targets` from `offsets[i]` to
    /// `offsets[i + 1]`, without repeats or loops. It takes less memory than `from_links`.
    pub fn from_outward(ids: Vec<u32>, offsets: Vec<u64>, targets: Vec<u32>) -> Self {
        let (inward_offsets, inward) = transpose(&offsets, &targets);
        let core = Core::find((&offsets, &targets), (&inward_offsets, &inward));
        Graph { ids, offsets: inward_offsets, targets: inward, component_size: vec![], core: Some(core) }
    }

    /// Read an edge list: a pair of numbers a line, in text that may be gzipped, as from SNAP.
    /// Other lines are left out. Nodes are renumbered in the order of their ids.
    pub fn from_edge_list(path: &Path) -> Result<Self> {
        let (ids, edges) = read_pairs(path)?;
        let graph = Self::from_edges(ids.len(), &edges);
        Ok(Graph { ids, ..graph })
    }

    /// The same, taking each pair as a link from the first node to the second.
    pub fn from_link_list(path: &Path) -> Result<Self> {
        let (ids, links) = read_pairs(path)?;
        let graph = Self::from_links(ids.len(), &links);
        Ok(Graph { ids, ..graph })
    }

    /// A directed graph from a list of links sorted by the node they're from, numbered from 0 to
    /// below `n`, as Common Crawl's are. It holds only the finished arrays in memory, so it can read
    /// lists that `from_link_list` can't. The file may be gzipped.
    pub fn from_sorted_links(path: &Path, n: usize) -> Result<Self> {
        let mut text = open(path)?;
        let (mut offsets, mut targets, mut line) = (vec![0u64; n + 1], Vec::new(), Vec::new());
        let mut last = (0, None);
        while let Some((from, to)) = next_pair(&mut text, &mut line)? {
            if from < last.0 || from.max(to) as usize >= n {
                return Err(Error::new(ErrorKind::InvalidData, format!("{from} {to} is out of order or range")));
            }
            if from != to && last != (from, Some(to)) {
                targets.push(to);
                offsets[from as usize + 1] += 1;
            }
            last = (from, Some(to));
        }
        add_up(&mut offsets);
        Ok(Self::from_outward((0..n as u32).collect(), offsets, targets))
    }

    /// Save it in a format that `load` reads much faster than an edge list.
    pub fn save(&self, path: &Path) -> Result<()> {
        let (signature, core) = match &self.core {
            Some(core) => (DIRECTED, [&core.reaches[..], &core.reached[..]]),
            None => (UNDIRECTED, [&[][..], &[][..]]),
        };
        let sizes = [self.n_nodes() as u64, self.targets.len() as u64];
        let parts = [
            &signature,
            bytemuck::bytes_of(&sizes),
            bytemuck::cast_slice(&self.ids),
            bytemuck::cast_slice(&self.offsets),
            bytemuck::cast_slice(&self.targets),
            bytemuck::cast_slice(&self.component_size), // only in an undirected graph
            bytemuck::cast_slice(core[0]),              // and these only in a directed one
            bytemuck::cast_slice(core[1]),
        ];
        let mut file = BufWriter::new(File::create(path)?);
        parts.iter().try_for_each(|part| file.write_all(part))?;
        file.flush()
    }

    /// Read what `save` wrote.
    pub fn load(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let (directed, n, arcs) = read_header(&mut file)?;
        let mut graph = Graph {
            ids: read_numbers(&mut file, n)?,
            offsets: read_numbers(&mut file, n + 1)?,
            targets: read_numbers(&mut file, arcs)?,
            component_size: vec![],
            core: None,
        };
        if directed {
            graph.core = Some(Core::new(read_flags(&mut file, n)?, read_flags(&mut file, n)?));
        } else {
            graph.component_size = read_numbers(&mut file, n)?;
        }
        Ok(graph)
    }
}

impl Core {
    fn new(reaches: Vec<bool>, reached: Vec<bool>) -> Self {
        Core { size: reaches.iter().filter(|&&yes| yes).count() as u32, reaches, reached }
    }

    /// Take the node with the most ways through it, and search from it both ways. In a web graph
    /// that's all but sure to be in the largest strongly connected part.
    fn find(outward: Adjacency, inward: Adjacency) -> Self {
        let degree = |offsets: &[u64], node: usize| offsets[node + 1] - offsets[node];
        let ways = |node: &usize| degree(outward.0, *node) as u128 * degree(inward.0, *node) as u128;
        match (0..outward.0.len() - 1).max_by_key(ways) {
            Some(node) => Core::new(reachable(inward, node), reachable(outward, node)),
            None => Core::new(vec![], vec![]),
        }
    }
}

/// Where each node's neighbours start, and the neighbours.
type Adjacency<'a> = (&'a [u64], &'a [u32]);

/// Sort arcs into adjacency arrays, without repeats.
fn adjacency(n: usize, mut arcs: Vec<(u32, u32)>) -> (Vec<u64>, Vec<u32>) {
    arcs.par_sort_unstable();
    arcs.dedup();
    let mut offsets = vec![0u64; n + 1];
    arcs.iter().for_each(|&(from, _)| offsets[from as usize + 1] += 1);
    add_up(&mut offsets);
    (offsets, arcs.into_par_iter().map(|(_, to)| to).collect())
}

/// Turn counts, each a place along, into where each starts.
fn add_up(offsets: &mut [u64]) {
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
}

/// The same arcs the other way round. Neighbours come out ascending.
fn transpose(offsets: &[u64], targets: &[u32]) -> (Vec<u64>, Vec<u32>) {
    let mut starts = vec![0u64; offsets.len()];
    targets.iter().for_each(|&to| starts[to as usize + 1] += 1);
    add_up(&mut starts);
    let (mut next, mut sources) = (starts.clone(), vec![0u32; targets.len()]);
    for from in 0..offsets.len() - 1 {
        for &to in &targets[offsets[from] as usize..offsets[from + 1] as usize] {
            sources[next[to as usize] as usize] = from as u32;
            next[to as usize] += 1;
        }
    }
    (starts, sources)
}

/// Whether each node can be reached from one.
fn reachable((offsets, targets): Adjacency, from: usize) -> Vec<bool> {
    let mut seen = vec![false; offsets.len() - 1];
    seen[from] = true;
    let mut queue = vec![from as u32];
    while let Some(node) = queue.pop() {
        for &next in &targets[offsets[node as usize] as usize..offsets[node as usize + 1] as usize] {
            if !std::mem::replace(&mut seen[next as usize], true) {
                queue.push(next);
            }
        }
    }
    seen
}

/// Whether a saved graph is directed, and how many nodes and arcs it has.
fn read_header(file: &mut File) -> Result<(bool, usize, usize)> {
    let mut signature = [0; UNDIRECTED.len()];
    file.read_exact(&mut signature)?;
    if ![UNDIRECTED, DIRECTED].contains(&signature) {
        return Err(Error::new(ErrorKind::InvalidData, "not a graph saved by this version"));
    }
    let sizes: Vec<u64> = read_numbers(file, 2)?;
    Ok((signature == DIRECTED, sizes[0] as usize, sizes[1] as usize))
}

fn read_flags(file: &mut File, count: usize) -> Result<Vec<bool>> {
    Ok(read_numbers::<u8>(file, count)?.into_iter().map(|flag| flag != 0).collect())
}

/// The next pair in a text, or None at its end. `line` is somewhere to read into.
fn next_pair(text: &mut dyn BufRead, line: &mut Vec<u8>) -> Result<Option<(u32, u32)>> {
    loop {
        line.clear();
        if text.read_until(b'\n', line)? == 0 {
            return Ok(None);
        }
        if let Some(pair) = parse(line) {
            return Ok(Some(pair));
        }
    }
}

type Pairs = Vec<(u32, u32)>;

/// The pairs in a text file, renumbered in the order of their ids, and those ids.
fn read_pairs(path: &Path) -> Result<(Vec<u32>, Pairs)> {
    let mut pairs = Vec::new();
    for line in open(path)?.split(b'\n') {
        if let Some(pair) = parse(&line?) {
            pairs.push(pair);
        }
    }
    let mut ids: Vec<u32> = pairs.par_iter().flat_map_iter(|&(a, b)| [a, b]).collect();
    ids.par_sort_unstable();
    ids.dedup();
    let number = |id| ids.binary_search(&id).expect("every id is in the list") as u32;
    pairs.par_iter_mut().for_each(|(a, b)| (*a, *b) = (number(*a), number(*b)));
    Ok((ids, pairs))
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

    /// 0 -> 1 -> 2 -> 0 is the core; 3 leads in, 4 is led to, 5 leads to 4 alone, and 6 -> 7 is apart.
    fn links() -> Graph {
        Graph::from_links(8, &[(0, 1), (1, 2), (2, 0), (3, 0), (2, 4), (5, 4), (6, 7), (0, 1), (4, 4)])
    }

    #[test]
    fn links_go_one_way() {
        let graph = links();
        assert_eq!(graph.neighbors(0), [2, 3]);
        assert_eq!(graph.neighbors(1), [0]);
        assert_eq!(graph.neighbors(4), [2, 5]);
        assert_eq!(graph.degree(3), 0);
    }

    #[test]
    fn a_core_knows_what_reaches_it_and_what_it_reaches() {
        let core = links().core.unwrap();
        let which = |known: &[bool]| (0..8).filter(|&i| known[i]).collect::<Vec<_>>();
        assert_eq!(which(&core.reaches), [0, 1, 2, 3]);
        assert_eq!(which(&core.reached), [0, 1, 2, 4]);
        assert_eq!(core.size, 4);
    }

    #[test]
    fn saving_a_directed_graph_changes_nothing() {
        let (graph, file) = (links(), Temporary::new("directed.graph", b""));
        graph.save(&file.0).unwrap();
        assert_eq!(Graph::load(&file.0).unwrap(), graph);
    }

    #[test]
    fn a_link_list_keeps_its_ids_and_directions() {
        let file = Temporary::new("links.txt", EDGE_LIST.as_bytes());
        let graph = Graph::from_link_list(&file.0).unwrap();
        assert_eq!(graph.ids, [7, 10, 30, 99, 100]);
        assert_eq!((graph.neighbors(0), graph.neighbors(3)), (&[2][..], &[][..]));
        // 30 -> 7, and nothing -> 99
    }

    #[test]
    fn sorted_links_give_the_same_graph() {
        let file = Temporary::new("sorted.txt", b"0\t1\n1\t2\n2\t0\n2\t4\n3\t0\n4\t4\n5\t4\n5\t4\n6\t7\n");
        assert_eq!(Graph::from_sorted_links(&file.0, 8).unwrap(), links());
        assert!(Graph::from_sorted_links(&file.0, 7).is_err(), "7 is out of range");
        let unsorted = Temporary::new("unsorted.txt", b"1\t2\n0\t1\n");
        assert!(Graph::from_sorted_links(&unsorted.0, 3).is_err());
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
