use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::available_parallelism;

use parking_lot::{Condvar, Mutex};

use crate::PHOTO_2;
use crate::codec::{Codec, CodecError, CodecId};
use crate::photo::coder::{Decoder, Encoder};
use crate::photo::container::{STORED, Skeleton, read_number, write_number};
use crate::photo::jpeg::{Block, Frame};
use crate::photo::model::{CompMeta, code_strip};
use crate::photo::tables::{TableError, Tables};

/// Default number of MCU rows per parallel strip in [`Photo2`].
pub const DEFAULT_STRIP_MCU_ROWS: u8 = 16;

const MAX_JPEG_BYTES: usize = 1 << 26;
const MAX_TABLE_FILE_BYTES: u64 = 32 << 20;
const CHECKSUM_BYTES: usize = 4;
const LEAST_BITS_PER_BLOCK: usize = 1;
const MAX_STRIPPED_ZEROS: usize = 24;
const STRIPPED: u8 = 2;
const MAX_POOL_WORKERS: usize = 16;

type Job = Box<dyn FnOnce() + Send + 'static>;
type StripBlocks = Vec<Vec<Block>>;

static STRIP_POOL: OnceLock<StripPool> = OnceLock::new();
static MAX_PHOTO_THREADS: AtomicUsize = AtomicUsize::new(0);
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) fn configure_max_threads(max_threads: Option<usize>) {
    MAX_PHOTO_THREADS.store(max_threads.unwrap_or(0), Ordering::Release);
}

struct PoolState {
    queue: VecDeque<Job>,
}

struct StripPool {
    workers: usize,
    state: Arc<(Mutex<PoolState>, Condvar)>,
}

impl StripPool {
    fn global() -> &'static Self {
        STRIP_POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let cap = MAX_PHOTO_THREADS.load(Ordering::Acquire);
        let desired = if cap > 0 {
            cap.clamp(1, MAX_POOL_WORKERS)
        } else {
            available_parallelism()
                .map_or(1, usize::from)
                .clamp(1, MAX_POOL_WORKERS)
        };
        let state = Arc::new((
            Mutex::new(PoolState {
                queue: VecDeque::new(),
            }),
            Condvar::new(),
        ));
        let mut spawned = 0usize;
        if desired > 1 {
            for idx in 0..desired {
                let shared = Arc::clone(&state);
                let res = std::thread::Builder::new()
                    .name(format!("photo2-{idx}"))
                    .spawn(move || worker_loop(&shared));
                if res.is_ok() {
                    spawned += 1;
                }
            }
        }
        Self {
            workers: spawned.max(1),
            state,
        }
    }

    fn execute(&self, job: Job) {
        let (lock, cv) = &*self.state;
        lock.lock().queue.push_back(job);
        cv.notify_one();
    }
}

fn worker_loop(state: &(Mutex<PoolState>, Condvar)) {
    let (lock, cv) = state;
    loop {
        let job = {
            let mut guard = lock.lock();
            while guard.queue.is_empty() {
                cv.wait(&mut guard);
            }
            guard.queue.pop_front()
        };
        if let Some(job) = job {
            let _ = catch_unwind(AssertUnwindSafe(job));
        }
    }
}

struct Barrier {
    pending: Mutex<usize>,
    done: Condvar,
}

impl Barrier {
    fn new(count: usize) -> Arc<Self> {
        Arc::new(Self {
            pending: Mutex::new(count),
            done: Condvar::new(),
        })
    }

    fn finish_one(&self) {
        let mut guard = self.pending.lock();
        *guard = guard.saturating_sub(1);
        if *guard == 0 {
            self.done.notify_all();
        }
    }

    fn wait(&self) {
        let mut guard = self.pending.lock();
        while *guard > 0 {
            self.done.wait(&mut guard);
        }
    }
}

/// Parallel strip-based bit-exact JPEG recompression codec (`photo-2`).
#[derive(Default)]
pub struct Photo2 {
    tables: OnceLock<Result<Arc<Tables>, TableError>>,
    strip_mcu_rows: u8,
}

impl Photo2 {
    /// Construct a `photo-2` codec with [`DEFAULT_STRIP_MCU_ROWS`] strip height.
    pub const fn new() -> Self {
        Self {
            tables: OnceLock::new(),
            strip_mcu_rows: DEFAULT_STRIP_MCU_ROWS,
        }
    }

    /// Override the number of MCU rows encoded per parallel strip (minimum 1).
    #[must_use]
    pub fn with_strip_mcu_rows(mut self, rows: u8) -> Self {
        self.strip_mcu_rows = rows.max(1);
        self
    }

    /// Load `photo-2` model tables from a zstd-compressed table bundle.
    pub fn from_zstd_tables(bytes: &[u8]) -> Result<Self, TableError> {
        let loaded = Arc::new(Tables::load_zstd(bytes)?);
        let cell = OnceLock::new();
        let _ = cell.set(Ok(loaded));
        Ok(Self {
            tables: cell,
            strip_mcu_rows: DEFAULT_STRIP_MCU_ROWS,
        })
    }

    /// Load cached zstd tables from `path`, rebuilding and writing them atomically if absent or corrupt.
    pub fn open_or_cache_zstd(path: &Path) -> Result<Self, TableError> {
        if let Ok(bytes) = read_bounded_regular_file(path, MAX_TABLE_FILE_BYTES)
            && let Ok(codec) = Self::from_zstd_tables(&bytes)
        {
            return Ok(codec);
        }
        let packed = Tables::pack_zstd_builtin(3)?;
        let _ = write_file_atomic(path, &packed);
        Self::from_zstd_tables(&packed)
    }

    /// Export built-in `photo-2` tables compressed with zstd at `level`.
    pub fn export_zstd_tables(level: i32) -> Result<Vec<u8>, TableError> {
        Tables::pack_zstd_builtin(level)
    }

    /// Return `true` if `packed` holds raw pass-through JPEG bytes rather than parallel strips.
    pub fn is_stored(packed: &[u8]) -> bool {
        packed.get(CHECKSUM_BYTES) == Some(&STORED)
    }

    const fn effective_strip_rows(&self) -> u8 {
        if self.strip_mcu_rows == 0 {
            DEFAULT_STRIP_MCU_ROWS
        } else {
            self.strip_mcu_rows
        }
    }

    fn tables(&self) -> Result<Arc<Tables>, CodecError> {
        let tables = self.tables.get_or_init(Tables::builtin);
        tables
            .as_ref()
            .map(Arc::clone)
            .map_err(|_| CodecError::Damaged("built-in photo table"))
    }

    fn model(&self, jpeg: &[u8]) -> Result<Option<Vec<u8>>, CodecError> {
        let tables = self.tables()?;
        Ok(model_strips(&tables, jpeg, self.effective_strip_rows()))
    }

    fn rebuild(&self, mut body: &[u8], raw_size: usize) -> Result<Vec<u8>, CodecError> {
        let (&strip_mcu_rows, rest) = body
            .split_first()
            .ok_or(CodecError::Damaged("strip header"))?;
        if strip_mcu_rows == 0 {
            return Err(CodecError::Damaged("strip rows"));
        }
        body = rest;
        let skeleton = Skeleton::read(&mut body).ok_or(CodecError::Damaged("header"))?;
        let mut headers = skeleton.headers().ok_or(CodecError::Damaged("markers"))?;
        let block_count = headers.frame.block_count();
        if headers.frame.units.height == 0
            || block_count == 0
            || block_count * LEAST_BITS_PER_BLOCK > raw_size * 8
        {
            return Err(CodecError::Damaged("size does not match"));
        }
        let strip_rows = usize::from(strip_mcu_rows);
        let expected_strips = headers.frame.units.height.div_ceil(strip_rows);
        let strip_count = read_number(&mut body).ok_or(CodecError::Damaged("strip count"))?;
        if strip_count != expected_strips || strip_count == 0 {
            return Err(CodecError::Damaged("strip count mismatch"));
        }
        let mut lengths = Vec::with_capacity(strip_count);
        let mut total_bytes = 0usize;
        for _ in 0..strip_count {
            let len = read_number(&mut body).ok_or(CodecError::Damaged("strip length"))?;
            if len == 0 {
                return Err(CodecError::Damaged("empty strip"));
            }
            total_bytes = total_bytes
                .checked_add(len)
                .ok_or(CodecError::Damaged("strip length overflow"))?;
            lengths.push(len);
        }
        if body.len() != total_bytes {
            return Err(CodecError::Damaged("strip body size"));
        }
        let mut strip_inputs = Vec::with_capacity(strip_count);
        let mut cursor = body;
        for len in lengths {
            let (chunk, after) = cursor
                .split_at_checked(len)
                .ok_or(CodecError::Damaged("strip body"))?;
            strip_inputs.push(chunk);
            cursor = after;
        }

        headers.frame.allocate();
        let tables = self.tables()?;
        decode_strips_parallel(&tables, &mut headers.frame, strip_rows, &strip_inputs)
            .ok_or(CodecError::Damaged("coefficients"))?;

        let jpeg = skeleton
            .render(&headers, raw_size)
            .ok_or(CodecError::Damaged("scan"))?;
        if jpeg.len() != raw_size {
            return Err(CodecError::Damaged("size does not match"));
        }
        Ok(jpeg)
    }
}

impl Codec for Photo2 {
    fn id(&self) -> CodecId {
        PHOTO_2
    }

    fn name(&self) -> &'static str {
        "photo-2"
    }

    fn encode(&self, jpeg: &[u8]) -> Result<Vec<u8>, CodecError> {
        if jpeg.len() > MAX_JPEG_BYTES {
            return Err(CodecError::TooLarge(jpeg.len()));
        }
        let modelled = self.model(jpeg)?.filter(|packed| {
            if packed.len() > jpeg.len() + CHECKSUM_BYTES {
                return false;
            }
            #[cfg(debug_assertions)]
            if self.decode(packed, jpeg.len()).as_deref() != Ok(jpeg) {
                return false;
            }
            true
        });
        Ok(modelled.unwrap_or_else(|| {
            let mut packed = checksum(jpeg).to_vec();
            packed.push(STORED);
            packed.extend_from_slice(jpeg);
            packed
        }))
    }

    fn decode(&self, packed: &[u8], raw_size: usize) -> Result<Vec<u8>, CodecError> {
        if raw_size > MAX_JPEG_BYTES {
            return Err(CodecError::TooLarge(raw_size));
        }
        let short = CodecError::Damaged("file is too short");
        let (expected, body) = packed
            .split_first_chunk::<CHECKSUM_BYTES>()
            .ok_or_else(|| short.clone())?;
        let jpeg = match body.split_first().ok_or(short)? {
            (&STORED, jpeg) if jpeg.len() == raw_size => jpeg.to_vec(),
            (&STORED, _) => return Err(CodecError::Damaged("size does not match")),
            (&STRIPPED, rest) => self.rebuild(rest, raw_size)?,
            _ => return Err(CodecError::Damaged("unknown photo-2 mode")),
        };
        if checksum(&jpeg) != *expected {
            return Err(CodecError::Damaged("checksum does not match"));
        }
        Ok(jpeg)
    }
}

fn model_strips(tables: &Arc<Tables>, jpeg: &[u8], strip_mcu_rows: u8) -> Option<Vec<u8>> {
    let (skeleton, mut headers) = Skeleton::split(jpeg)?;
    let block_count = headers.frame.block_count();
    if headers.frame.units.height == 0
        || block_count == 0
        || block_count * LEAST_BITS_PER_BLOCK > jpeg.len() * 8
    {
        return None;
    }
    let skeleton_bytes = skeleton.write(&headers.frame);
    let mut parsed_slice = skeleton_bytes.as_slice();
    let parsed = Skeleton::read(&mut parsed_slice)?;
    if !parsed_slice.is_empty() || parsed != skeleton || parsed.headers().is_none() {
        return None;
    }
    let strip_rows = usize::from(strip_mcu_rows.max(1));
    let strip_bodies = encode_strips_parallel(tables, &mut headers.frame, strip_rows)?;
    let body_total: usize = strip_bodies.iter().map(Vec::len).sum();
    let mut packed = Vec::with_capacity(
        CHECKSUM_BYTES + 2 + skeleton_bytes.len() + strip_bodies.len() * 4 + body_total + 16,
    );
    packed.extend_from_slice(&checksum(jpeg));
    packed.push(STRIPPED);
    packed.push(strip_mcu_rows.max(1));
    packed.extend_from_slice(&skeleton_bytes);
    write_number(&mut packed, strip_bodies.len());
    for strip in &strip_bodies {
        write_number(&mut packed, strip.len());
    }
    for strip in strip_bodies {
        packed.extend_from_slice(&strip);
    }
    Some(packed)
}

fn extract_comp_meta(frame: &Frame) -> Vec<CompMeta> {
    frame
        .components
        .iter()
        .map(|comp| CompMeta {
            across: comp.across,
            down: comp.down,
            width: comp.stored.width,
            quant: comp.quant,
        })
        .collect()
}

fn strip_chunk_blocks(meta: CompMeta, strip_rows: usize) -> Option<usize> {
    let count = strip_rows.checked_mul(meta.down)?.checked_mul(meta.width)?;
    (count > 0).then_some(count)
}

fn encode_strips_parallel(
    tables: &Arc<Tables>,
    frame: &mut Frame,
    strip_rows: usize,
) -> Option<Vec<Vec<u8>>> {
    let strip_count = frame.units.height.div_ceil(strip_rows);
    if strip_count == 0 {
        return None;
    }
    let meta = extract_comp_meta(frame);
    let pool = StripPool::global();
    if strip_count == 1 || pool.workers <= 1 {
        let mut strips: Vec<Vec<&mut [Block]>> = (0..strip_count)
            .map(|_| Vec::with_capacity(meta.len()))
            .collect();
        for (comp, &cm) in frame.components.iter_mut().zip(&meta) {
            let chunk_blocks = strip_chunk_blocks(cm, strip_rows)?;
            let mut count = 0usize;
            for (idx, chunk) in comp.blocks.chunks_mut(chunk_blocks).enumerate() {
                strips.get_mut(idx)?.push(chunk);
                count += 1;
            }
            if count != strip_count {
                return None;
            }
        }
        let mut out = Vec::with_capacity(strip_count);
        for strip in &mut strips {
            let mut encoder = Encoder::new();
            code_strip(tables, &mut encoder, &meta, strip)?;
            let (body, stripped_zeros) = encoder.finish();
            if body.is_empty() || stripped_zeros > MAX_STRIPPED_ZEROS {
                return None;
            }
            out.push(body);
        }
        return Some(out);
    }

    let meta_arc: Arc<[CompMeta]> = Arc::from(meta);
    let results: Arc<Mutex<Vec<Option<Vec<u8>>>>> = Arc::new(Mutex::new(vec![None; strip_count]));
    let barrier = Barrier::new(strip_count);
    for strip_idx in 0..strip_count {
        let mut owned_strip: Vec<Vec<Block>> = Vec::with_capacity(frame.components.len());
        for (comp, &cm) in frame.components.iter().zip(meta_arc.iter()) {
            let chunk_blocks = strip_chunk_blocks(cm, strip_rows)?;
            let start = strip_idx.checked_mul(chunk_blocks)?;
            let end = start.saturating_add(chunk_blocks).min(comp.blocks.len());
            if start >= end {
                return None;
            }
            owned_strip.push(comp.blocks[start..end].to_vec());
        }
        let tables = Arc::clone(tables);
        let meta = Arc::clone(&meta_arc);
        let results = Arc::clone(&results);
        let barrier = Arc::clone(&barrier);
        pool.execute(Box::new(move || {
            let mut refs: Vec<&mut [Block]> =
                owned_strip.iter_mut().map(Vec::as_mut_slice).collect();
            let mut encoder = Encoder::new();
            let packed = code_strip(&tables, &mut encoder, &meta, &mut refs).and_then(|()| {
                let (body, stripped_zeros) = encoder.finish();
                (!body.is_empty() && stripped_zeros <= MAX_STRIPPED_ZEROS).then_some(body)
            });
            results.lock()[strip_idx] = packed;
            barrier.finish_one();
        }));
    }
    barrier.wait();
    let guard = results.lock();
    guard.iter().cloned().collect()
}

fn decode_strips_parallel(
    tables: &Arc<Tables>,
    frame: &mut Frame,
    strip_rows: usize,
    inputs: &[&[u8]],
) -> Option<()> {
    let strip_count = frame.units.height.div_ceil(strip_rows);
    if strip_count == 0 || strip_count != inputs.len() {
        return None;
    }
    let meta = extract_comp_meta(frame);
    let pool = StripPool::global();
    if strip_count == 1 || pool.workers <= 1 {
        let mut strips: Vec<Vec<&mut [Block]>> = (0..strip_count)
            .map(|_| Vec::with_capacity(meta.len()))
            .collect();
        for (comp, &cm) in frame.components.iter_mut().zip(&meta) {
            let chunk_blocks = strip_chunk_blocks(cm, strip_rows)?;
            let mut count = 0usize;
            for (idx, chunk) in comp.blocks.chunks_mut(chunk_blocks).enumerate() {
                strips.get_mut(idx)?.push(chunk);
                count += 1;
            }
            if count != strip_count {
                return None;
            }
        }
        for (strip, &bytes) in strips.iter_mut().zip(inputs) {
            let mut decoder = Decoder::new(bytes);
            code_strip(tables, &mut decoder, &meta, strip)?;
        }
        return Some(());
    }

    let meta_arc: Arc<[CompMeta]> = Arc::from(meta);
    let results: Arc<Mutex<Vec<Option<StripBlocks>>>> =
        Arc::new(Mutex::new(vec![None; strip_count]));
    let barrier = Barrier::new(strip_count);
    for (strip_idx, &input) in inputs.iter().enumerate() {
        let mut lens = Vec::with_capacity(frame.components.len());
        for (comp, &cm) in frame.components.iter().zip(meta_arc.iter()) {
            let chunk_blocks = strip_chunk_blocks(cm, strip_rows)?;
            let start = strip_idx.checked_mul(chunk_blocks)?;
            let end = start.saturating_add(chunk_blocks).min(comp.blocks.len());
            if start >= end {
                return None;
            }
            lens.push(end - start);
        }
        let owned_input = input.to_vec();
        let tables = Arc::clone(tables);
        let meta = Arc::clone(&meta_arc);
        let results = Arc::clone(&results);
        let barrier = Arc::clone(&barrier);
        pool.execute(Box::new(move || {
            let mut owned_strip: Vec<Vec<Block>> =
                lens.into_iter().map(|n| vec![[0; 64]; n]).collect();
            let mut refs: Vec<&mut [Block]> =
                owned_strip.iter_mut().map(Vec::as_mut_slice).collect();
            let mut decoder = Decoder::new(&owned_input);
            let blocks = code_strip(&tables, &mut decoder, &meta, &mut refs).map(|()| owned_strip);
            results.lock()[strip_idx] = blocks;
            barrier.finish_one();
        }));
    }
    barrier.wait();
    let decoded_strips = results.lock().drain(..).collect::<Option<Vec<_>>>()?;
    for (strip_idx, strip_comps) in decoded_strips.into_iter().enumerate() {
        for ((comp, &cm), blocks) in frame
            .components
            .iter_mut()
            .zip(meta_arc.iter())
            .zip(strip_comps)
        {
            let chunk_blocks = strip_chunk_blocks(cm, strip_rows)?;
            let start = strip_idx.checked_mul(chunk_blocks)?;
            let end = start.checked_add(blocks.len())?;
            comp.blocks.get_mut(start..end)?.copy_from_slice(&blocks);
        }
    }
    Some(())
}

fn checksum(jpeg: &[u8]) -> [u8; CHECKSUM_BYTES] {
    crc32c::crc32c(jpeg).to_le_bytes()
}

fn read_bounded_regular_file(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    if meta.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file exceeds maximum size",
        ));
    }
    let file = File::open(path)?;
    let mut out = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0).min(64 << 10));
    file.take(max_bytes + 1).read_to_end(&mut out)?;
    if out.len() as u64 > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file exceeds maximum size",
        ));
    }
    Ok(out)
}

fn write_file_atomic(final_path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = final_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let pid = std::process::id();
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = final_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("tmp");
    let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
    let write_res = (|| -> io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Ok(dir_file) = File::open(parent) {
        let _ = dir_file.sync_all();
    }
    Ok(())
}
