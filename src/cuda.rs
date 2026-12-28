//! HyperBall on an NVIDIA GPU. The graph and the counters both have to fit in its memory.

use crate::graph::Graph;
use crate::hll::{self, Estimator};
use crate::measures::Totals;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig, PushKernelArg,
    ValidAsZeroBits,
};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;
use std::time::Instant;

type Driver<T> = Result<T, DriverError>;

/// Neighbours a warp joins before others help.
const CHUNK: u64 = 2048;
const THREADS: u32 = 128;
/// Threads in a warp.
const LANES: u32 = 32;
/// Enough blocks to fill any current GPU. Each works until there's nothing left to take.
const BLOCKS: u32 = 1024;
/// With more than this share of the arcs leading from changed nodes, it's quicker to look at
/// every node than to work out which to.
const WORTH_LISTING: f64 = 0.25;

unsafe impl DeviceRepr for Totals {}
unsafe impl ValidAsZeroBits for Totals {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GraphArg {
    offsets: u64,
    targets: u64,
    nodes: u32,
}
unsafe impl DeviceRepr for GraphArg {}

#[repr(C)]
#[derive(Clone, Copy)]
struct EstimatorArg {
    raw_estimates: u64,
    biases: u64,
    entries: u32,
    precision: u32,
    alpha: f64,
    linear_up_to: f64,
}
unsafe impl DeviceRepr for EstimatorArg {}

/// How to run.
#[derive(Clone, Copy)]
pub struct Options {
    /// From 4 to 12. A counter takes 2^precision bytes, and is about 104 / sqrt(2^precision) %
    /// off before correction.
    pub precision: u8,
    /// Another seed gives other estimates.
    pub seed: u64,
    /// Stop after this many steps. A run stops by itself when it finds nothing new. The corrected
    /// measures are only right for a run that wasn't stopped.
    pub max_steps: usize,
    /// Leave out nodes and neighbours that can't have changed.
    pub skip_unchanged: bool,
}

/// What a step did.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// Nodes looked at.
    pub joined: u32,
    /// Nodes whose counter changed.
    pub changed: u32,
    /// How long it took.
    pub seconds: f64,
}

/// What a run found.
pub struct Outcome {
    /// For each node.
    pub totals: Vec<Totals>,
    /// What each step did. The last found nothing new, unless the run was stopped.
    pub steps: Vec<Step>,
    /// For the counters and the steps, with the graph already on the GPU.
    pub seconds: f64,
}

struct Kernels {
    start: CudaFunction,
    /// By the log of how many words of a counter each of a warp's lanes has.
    join_chunks: Vec<CudaFunction>,
    join_nodes: Vec<CudaFunction>,
    mark: CudaFunction,
    list_marked: CudaFunction,
}

impl Kernels {
    fn load(context: &Arc<CudaContext>) -> Driver<Self> {
        let module = context.load_module(Ptx::from(include_str!(concat!(env!("OUT_DIR"), "/hyperball.ptx"))))?;
        let versions = |name: &str| -> Driver<Vec<CudaFunction>> {
            [1, 2, 4, 8, 16].iter().map(|per_lane| module.load_function(&format!("{name}_{per_lane}"))).collect()
        };
        Ok(Kernels {
            start: module.load_function("start")?,
            join_chunks: versions("join_chunks")?,
            join_nodes: versions("join_nodes")?,
            mark: module.load_function("mark")?,
            list_marked: module.load_function("list_marked")?,
        })
    }
}

/// The estimator's tables on the GPU.
struct Tables {
    raw_estimates: CudaSlice<f64>,
    biases: CudaSlice<f64>,
    estimator: Estimator,
    precision: u8,
}

impl Tables {
    fn upload(stream: &Arc<CudaStream>, precision: u8) -> Driver<Self> {
        let estimator = Estimator::new(precision);
        Ok(Tables {
            raw_estimates: stream.memcpy_stod(estimator.bias.raw_estimates)?,
            biases: stream.memcpy_stod(estimator.bias.biases)?,
            estimator,
            precision,
        })
    }

    fn arg(&self, stream: &Arc<CudaStream>) -> EstimatorArg {
        EstimatorArg {
            raw_estimates: address(&self.raw_estimates, stream),
            biases: address(&self.biases, stream),
            entries: self.estimator.bias.raw_estimates.len() as u32,
            precision: self.precision as u32,
            alpha: self.estimator.alpha,
            linear_up_to: self.estimator.bias.linear_up_to,
        }
    }
}

/// Nodes with too many neighbours for one warp.
struct Hubs {
    count: u32,
    chunks: u32,
    bits: CudaSlice<u32>,
    ids: CudaSlice<u32>,
    first_chunk: CudaSlice<u32>,
    starts: CudaSlice<u64>,
    ends: CudaSlice<u64>,
}

/// A run in progress, from [`Gpu::start`].
pub struct Run<'a> {
    gpu: &'a Gpu,
    options: Options,
    tables: Tables,
    state: State,
    steps: usize,
    finished: bool,
}

impl Run<'_> {
    /// Take a step. None if the last one found nothing new, or was the last allowed.
    pub fn step(&mut self) -> Result<Option<Step>, DriverError> {
        if self.finished || self.steps >= self.options.max_steps {
            return Ok(None);
        }
        // In the first step everything is new
        let filter = self.options.skip_unchanged && self.steps > 0;
        let step = self.gpu.step(&mut self.state, &self.tables, filter, self.steps as u32 + 1)?;
        self.steps += 1;
        self.finished = step.changed == 0;
        Ok(Some(step))
    }

    /// Every node's totals over the steps so far, copied from the GPU. `last` is how many nodes
    /// are within that many steps, as counted.
    ///
    /// Until the run has finished, the corrected and scaled measures aren't right.
    pub fn totals(&self) -> Result<Vec<Totals>, DriverError> {
        self.gpu.read_all(&self.state.counters.totals)
    }
}

/// A graph on the GPU.
pub struct Gpu {
    stream: Arc<CudaStream>,
    kernels: Kernels,
    nodes: u32,
    arcs: u64,
    offsets: CudaSlice<u64>,
    targets: CudaSlice<u32>,
    hubs: Hubs,
    /// If so, a node's neighbours aren't the ones that it can change.
    directed: bool,
}

fn blocks(count: u32, threads: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (count.max(1), 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }
}

/// Never empty, since the driver won't allocate nothing.
fn upload<T: DeviceRepr + Default + Clone>(stream: &Arc<CudaStream>, data: &[T]) -> Driver<CudaSlice<T>> {
    if data.is_empty() {
        stream.memcpy_stod(&[T::default()])
    } else {
        stream.memcpy_stod(data)
    }
}

impl Hubs {
    fn find(stream: &Arc<CudaStream>, graph: &Graph) -> Driver<Self> {
        let mut bits = vec![0u32; graph.n_nodes().div_ceil(32)];
        let (mut ids, mut first_chunk, mut starts, mut ends) = (vec![], vec![0u32], vec![], vec![]);
        for node in (0..graph.n_nodes()).filter(|&node| graph.degree(node) as u64 > CHUNK) {
            bits[node / 32] |= 1 << (node % 32);
            ids.push(node as u32);
            for start in (graph.offsets[node]..graph.offsets[node + 1]).step_by(CHUNK as usize) {
                starts.push(start);
                ends.push((start + CHUNK).min(graph.offsets[node + 1]));
            }
            first_chunk.push(starts.len() as u32);
        }
        Ok(Hubs {
            count: ids.len() as u32,
            chunks: starts.len() as u32,
            bits: upload(stream, &bits)?,
            ids: upload(stream, &ids)?,
            first_chunk: upload(stream, &first_chunk)?,
            starts: upload(stream, &starts)?,
            ends: upload(stream, &ends)?,
        })
    }
}

/// What a run keeps for each node.
struct Counters {
    now: CudaSlice<u64>,
    next: CudaSlice<u64>,
    /// Joined chunks of the hubs' neighbours.
    partial: CudaSlice<u64>,
    totals: CudaSlice<Totals>,
}

/// Which nodes changed, a bit each, and which to look at next.
struct Marks {
    changed: CudaSlice<u32>,
    now_changed: CudaSlice<u32>,
    marked: CudaSlice<u32>,
    list: CudaSlice<u32>,
}

/// Single numbers that the kernels add to.
struct Tallies {
    /// How far through its list a kernel is.
    taken: CudaSlice<u32>,
    listed: CudaSlice<u32>,
    changes: CudaSlice<u32>,
    changed_arcs: CudaSlice<u64>,
}

struct State {
    counters: Counters,
    marks: Marks,
    tallies: Tallies,
}

impl Counters {
    /// Safety: the `start` kernel must fill them before they're read. `partial` is written before
    /// it's read at every step.
    unsafe fn allocate(stream: &Arc<CudaStream>, nodes: usize, words: usize, chunks: usize) -> Driver<Self> {
        Ok(Counters {
            now: stream.alloc(nodes * words)?,
            next: stream.alloc(nodes * words)?,
            partial: stream.alloc((chunks * words).max(1))?,
            totals: stream.alloc(nodes)?,
        })
    }
}

impl Marks {
    fn allocate(stream: &Arc<CudaStream>, nodes: usize) -> Driver<Self> {
        let bits = nodes.div_ceil(32);
        Ok(Marks {
            changed: stream.alloc_zeros(bits)?,
            now_changed: stream.alloc_zeros(bits)?,
            marked: stream.alloc_zeros(bits)?,
            list: stream.alloc_zeros(nodes)?,
        })
    }
}

impl Tallies {
    fn allocate(stream: &Arc<CudaStream>) -> Driver<Self> {
        Ok(Tallies {
            taken: stream.alloc_zeros(1)?,
            listed: stream.alloc_zeros(1)?,
            changes: stream.alloc_zeros(1)?,
            changed_arcs: stream.alloc_zeros(1)?,
        })
    }
}

impl Gpu {
    /// Copy a graph to the first GPU. Fails if there isn't one or the graph doesn't fit.
    pub fn new(graph: &Graph) -> Result<Self, DriverError> {
        let context = CudaContext::new(0)?;
        let stream = context.default_stream();
        Ok(Gpu {
            kernels: Kernels::load(&context)?,
            nodes: graph.n_nodes() as u32,
            arcs: graph.targets.len() as u64,
            offsets: upload(&stream, &graph.offsets)?,
            targets: upload(&stream, &graph.targets)?,
            hubs: Hubs::find(&stream, graph)?,
            directed: graph.core.is_some(),
            stream,
        })
    }

    /// Run HyperBall. Fails if the counters don't fit in the GPU's memory.
    ///
    /// # Panics
    /// If the precision isn't from 4 to 12.
    pub fn run(&self, options: &Options) -> Result<Outcome, DriverError> {
        self.run_counting(options, None)
    }

    /// Run it counting only some of the nodes, or all if None.
    ///
    /// # Panics
    /// If the precision isn't from 4 to 12, or `counted` isn't as long as the graph has nodes.
    pub fn run_counting(&self, options: &Options, counted: Option<&[bool]>) -> Result<Outcome, DriverError> {
        let started = Instant::now();
        let mut run = self.start_counting(options, counted)?;
        let mut steps = Vec::new();
        while let Some(step) = run.step()? {
            steps.push(step);
        }
        let seconds = started.elapsed().as_secs_f64();
        Ok(Outcome { totals: run.totals()?, steps, seconds })
    }

    /// Start a run to take a step at a time, to see the counts after each or to choose when to
    /// stop. Fails if the counters don't fit in the GPU's memory.
    ///
    /// # Panics
    /// If the precision isn't from 4 to 12.
    pub fn start(&self, options: &Options) -> Result<Run<'_>, DriverError> {
        self.start_counting(options, None)
    }

    fn start_counting(&self, options: &Options, counted: Option<&[bool]>) -> Driver<Run<'_>> {
        assert!((4..=12).contains(&options.precision), "precision {} isn't from 4 to 12", options.precision);
        assert!(counted.is_none_or(|counted| counted.len() == self.nodes as usize), "one for each node");
        let tables = Tables::upload(&self.stream, options.precision)?;
        let state = self.start_counters(options, counted)?;
        Ok(Run { gpu: self, options: *options, tables, state, steps: 0, finished: false })
    }

    fn start_counters(&self, options: &Options, counted: Option<&[bool]>) -> Driver<State> {
        let (stream, words) = (&self.stream, hll::words(options.precision));
        // Safety: `start` fills them, below.
        let counters = unsafe { Counters::allocate(stream, self.nodes as usize, words, self.hubs.chunks as usize) }?;
        let (marks, tallies) = (Marks::allocate(stream, self.nodes as usize)?, Tallies::allocate(stream)?);
        let mut state = State { counters, marks, tallies };
        let precision = options.precision as u32;
        let counted = counted.map(|counted| upload(stream, bytemuck::cast_slice::<bool, u8>(counted))).transpose()?;
        // The kernel takes no address to mean every node
        let counted_at = counted.as_ref().map_or(0, |counted| address(counted, stream));
        let mut launch = stream.launch_builder(&self.kernels.start);
        launch.arg(&mut state.counters.now).arg(&mut state.counters.next).arg(&mut state.counters.totals);
        launch.arg(&self.nodes).arg(&precision).arg(&options.seed).arg(&counted_at);
        // Safety, here and below: the arguments match the kernel's in hyperball.cu.
        unsafe { launch.launch(blocks(self.nodes.div_ceil(THREADS), THREADS)) }?;
        stream.synchronize()?; // before `counted` goes
        Ok(state)
    }

    fn graph(&self) -> GraphArg {
        let stream = &self.stream;
        GraphArg { offsets: address(&self.offsets, stream), targets: address(&self.targets, stream), nodes: self.nodes }
    }

    /// Take a step. `filter` leaves out what can't have changed.
    fn step(&self, state: &mut State, tables: &Tables, filter: bool, step: u32) -> Driver<Step> {
        let since = Instant::now();
        let listed = if filter { self.list(state)? } else { None };
        // The kernels take no address to mean every neighbour
        let changed = if filter { address(&state.marks.changed, &self.stream) } else { 0 };
        self.join_chunks(state, tables, changed)?;
        self.join_nodes(state, tables, (listed, changed), step)?;
        std::mem::swap(&mut state.counters.now, &mut state.counters.next);
        std::mem::swap(&mut state.marks.changed, &mut state.marks.now_changed);
        let changed = self.read(&state.tallies.changes)?;
        Ok(Step { joined: listed.unwrap_or(self.nodes), changed, seconds: since.elapsed().as_secs_f64() })
    }

    /// List the nodes that may change next, and return how many there are. None if that's not worth
    /// doing: look at them all.
    fn list(&self, state: &mut State) -> Driver<Option<u32>> {
        if self.directed || self.read(&state.tallies.changed_arcs)? as f64 > WORTH_LISTING * self.arcs as f64 {
            return Ok(None);
        }
        self.mark(state)?;
        let (marks, tallies) = (&mut state.marks, &mut state.tallies);
        self.stream.memset_zeros(&mut tallies.listed)?;
        let mut launch = self.stream.launch_builder(&self.kernels.list_marked);
        launch.arg(&marks.marked).arg(&self.nodes).arg(&mut marks.list).arg(&mut tallies.listed);
        unsafe { launch.launch(blocks(self.nodes.div_ceil(32 * THREADS), THREADS)) }?;
        self.read(&tallies.listed).map(Some)
    }

    /// Mark the nodes that changed, and their neighbours.
    fn mark(&self, state: &mut State) -> Driver<()> {
        let (marks, tallies) = (&mut state.marks, &mut state.tallies);
        self.stream.memset_zeros(&mut marks.marked)?;
        self.stream.memset_zeros(&mut tallies.taken)?;
        let graph = self.graph();
        let mut launch = self.stream.launch_builder(&self.kernels.mark);
        launch.arg(&graph).arg(&marks.changed).arg(&mut marks.marked).arg(&mut tallies.taken);
        unsafe { launch.launch(blocks(BLOCKS, THREADS)) }.map(|_| ())
    }

    /// Join the hubs' neighbours, if there are hubs, a chunk at a time.
    fn join_chunks(&self, state: &mut State, tables: &Tables, changed: u64) -> Driver<()> {
        if self.hubs.count == 0 {
            return Ok(());
        }
        self.stream.memset_zeros(&mut state.tallies.taken)?;
        let (graph, words) = (self.graph(), hll::words(tables.precision) as u32);
        let mut launch = self.stream.launch_builder(&self.kernels.join_chunks[version(words)]);
        launch.arg(&graph).arg(&state.counters.now).arg(&mut state.counters.partial);
        launch.arg(&self.hubs.starts).arg(&self.hubs.ends).arg(&self.hubs.chunks);
        launch.arg(&changed).arg(&mut state.tallies.taken).arg(&words);
        unsafe { launch.launch(blocks(BLOCKS.min(self.hubs.chunks), THREADS)) }.map(|_| ())
    }

    /// Join neighbours to the listed nodes, or to all of them if there's no list. `changed` is the
    /// address of the bits that say which neighbours matter, or 0 if all do.
    fn join_nodes(&self, state: &mut State, tables: &Tables, which: (Option<u32>, u64), step: u32) -> Driver<()> {
        let State { counters, marks, tallies } = state;
        self.stream.memset_zeros(&mut tallies.taken)?;
        self.stream.memset_zeros(&mut marks.now_changed)?;
        self.stream.memset_zeros(&mut tallies.changes)?;
        self.stream.memset_zeros(&mut tallies.changed_arcs)?;
        let ((listed, changed), graph, estimator) = (which, self.graph(), tables.arg(&self.stream));
        let list = listed.map_or(0, |_| address(&marks.list, &self.stream));
        let count = listed.unwrap_or(self.nodes);
        let version = version(hll::words(tables.precision) as u32);
        let mut launch = self.stream.launch_builder(&self.kernels.join_nodes[version]);
        launch.arg(&graph).arg(&counters.now).arg(&mut counters.next).arg(&mut counters.totals).arg(&estimator);
        launch.arg(&list).arg(&count).arg(&changed).arg(&mut marks.now_changed);
        launch.arg(&self.hubs.bits).arg(&self.hubs.ids).arg(&self.hubs.first_chunk).arg(&self.hubs.count);
        launch.arg(&counters.partial).arg(&mut tallies.taken);
        launch.arg(&mut tallies.changes).arg(&mut tallies.changed_arcs).arg(&step);
        unsafe { launch.launch(blocks(BLOCKS, THREADS)) }.map(|_| ())
    }

    fn read_all<T: DeviceRepr + Clone + Default + ValidAsZeroBits>(&self, from: &CudaSlice<T>) -> Driver<Vec<T>> {
        let values = self.stream.memcpy_dtov(from)?;
        self.stream.synchronize()?;
        Ok(values)
    }

    fn read<T: DeviceRepr + Clone + Default + ValidAsZeroBits>(&self, from: &CudaSlice<T>) -> Driver<T> {
        Ok(self.read_all(from)?[0].clone())
    }
}

/// Which of the kernels to use for counters of this many words.
fn version(words: u32) -> usize {
    words.div_ceil(LANES).ilog2() as usize
}

/// A buffer's address, for structs of arguments. Everything runs in order on one stream, and the
/// buffers outlive the launches they're used in.
fn address<T>(buffer: &CudaSlice<T>, stream: &Arc<CudaStream>) -> u64 {
    use cudarc::driver::DevicePtr;
    buffer.device_ptr(stream).0
}
