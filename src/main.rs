use crate::boarder_style::{NonWrap, Wrap};
use crate::kernels::LoadedModule;
use chrono::DateTime;
use core::{panic, time};
use csv::Writer;
use cuda_core::curand;

use cuda_core::CudaContext;
use cuda_device::{DisjointSlice, gpu_printf, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use indicatif::ProgressBar;
use minifb;
use rand::{Rng, RngExt, fill, rng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::io::{BufReader, Write, stdin, stdout};
use std::{
    collections::{HashMap, HashSet},
    default,
    fmt::Display,
    fs::File,
    hash::Hash,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use std::{env, fs, vec};
use uuid::Uuid;

const TILE: usize = 16;
const BLOCK_SIZE: u32 = 512;
mod gpuboard;

#[cuda_module]
mod kernels {
    use super::*;

    // Local stateless RNG
    #[inline(always)]
    fn philox_rng(mut counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
        const M0: u64 = 0xD251_1F53;
        const M1: u64 = 0xCD9E_8D57;
        const W0: u32 = 0x9E37_79B9;
        const W1: u32 = 0xBB67_AE85;

        let mut k = key;
        for _ in 0..10 {
            let p0 = (counter[0] as u64).wrapping_mul(M0);
            let p1 = (counter[2] as u64).wrapping_mul(M1);
            counter = [
                (p1 >> 32) as u32 ^ counter[1] ^ k[0],
                p1 as u32,
                (p0 >> 32) as u32 ^ counter[3] ^ k[1],
                p0 as u32,
            ];
            k[0] = k[0].wrapping_add(W0);
            k[1] = k[1].wrapping_add(W1);
        }
        counter
    }

    #[kernel]
    #[launch_bounds(BLOCK_SIZE)]
    #[launch_contract(domain = 1, block = (512, 1, 1))]
    pub fn update_cell(
        iteration: u32,
        cells: &[u8],
        width: usize,
        height: usize,
        survival: u64,
        update_chance: u64,
        seed: u64,
        wrap: boarder_style,
        mut board: DisjointSlice<u8>,
    ) {
        let idx = thread::index_1d();
        let i = idx.get();
        if width == 0 || height == 0 || i >= cells.len() {
            return;
        }
        let mut value = cells[i];
        //check if cell updates
        let key0 = [seed as u32, (seed >> 32) as u32];
        let counter0 = [i as u32, (i >> 32) as u32, iteration, 0];
        let output = philox_rng(counter0, key0);
        let updates = output[0];
        // if we update
        if ((updates as u64) < update_chance) {
            let x = i % width;
            let y = i / width;
            let mut count = 0;
            if wrap == boarder_style::Wrap {
                let left = if x == 0 { width - 1 } else { x - 1 };
                let right = if x + 1 == width { 0 } else { x + 1 };

                let top = if y == 0 { height - 1 } else { y - 1 };
                let bottom = if y + 1 == height { 0 } else { y + 1 };
                count = cells[top * width + left]
                    + cells[top * width + x]
                    + cells[top * width + right]
                    + cells[y * width + left]
                    + cells[y * width + right]
                    + cells[bottom * width + left]
                    + cells[bottom * width + x]
                    + cells[bottom * width + right];
            } else {
                if y > 0 {
                    count += cells[i - width];
                    if x > 0 {
                        count += cells[i - width - 1];
                    }
                    if x + 1 < width {
                        count += cells[i - width + 1];
                    }
                }
                if x > 0 {
                    count += cells[i - 1];
                }
                if x + 1 < width {
                    count += cells[i + 1];
                }
                if y + 1 < height {
                    count += cells[i + width];
                    if x > 0 {
                        count += cells[i + width - 1];
                    }
                    if x + 1 < width {
                        count += cells[i + width + 1];
                    }
                }
            }
            // TODO: implement random survive/death
            let temp_val: u8 = match count {
                // case 0 active neighbors
                0..=15 => (cells[i] == 1) as u8,
                // 1 active
                16..=31 => (cells[i] == 1 || cells[i] == 16) as u8,
                // 2 active
                32..=47 => 16 * (cells[i] != 0) as u8,
                // 3 active
                48..=53 => 16,
                // >3 active
                _ => (cells[i] == 1) as u8,
            };

            // check if inactive survive instantly
            value = if temp_val == 1 {
                //gpu_printf!("{}", random);
                ((output[1] as u64) < survival) as u8
            } else {
                temp_val
            };
        }
        //write value to matrix
        if let Some(elem) = board.get_mut(idx) {
            *elem = value;
        }
    }
}

#[derive(Serialize, Deserialize, Debug)]

struct Job {
    trials: usize,
    generations: usize,
    height: usize,
    width: usize,
    wrap: bool,
    fill_chance: f64,
    survival_chance: f64,
    update_chance: f64,
}

#[derive(serde::Serialize, Debug)]
struct CsvData {
    id: String,
    trial: usize,
    height: usize,
    width: usize,
    fill_chance: f64,
    update_chance: f64,
    generations: usize,
    wrap: bool,
    time: f64,
    alive: usize,
    inactive: usize,
    survival_chance: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum boarder_style {
    Wrap,
    NonWrap,
}

impl boarder_style {
    fn to_bool(&self) -> bool {
        match &self {
            Wrap => true,
            _ => false,
        }
    }
}
impl Display for boarder_style {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Wrap => write!(f, "Wrap"),
            NonWrap => write!(f, "NonWrap"),
        }
    }
}

impl Display for gpuboard::GpuBoard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for row in 0..self.height {
            for col in 0..self.width {
                match self.board[row * self.width + col] {
                    16 => write!(f, " ◼ ")?,
                    1 => write!(f, "x")?,
                    _ => write!(f, " ◻ ")?,
                }
            }
            write!(f, "\n")?;
        }
        Ok(())
    }
}

fn load_jobs(job_name: String) -> Result<Vec<Job>, Box<dyn Error>> {
    let mut path = std::env::current_dir()?;
    path.push(job_name);
    println!("opening jobs file at {:?}", path);
    let content = fs::read_to_string(path)?;
    let jobs: Vec<Job> = serde_json::from_str::<Vec<Job>>(&content)?;
    return Ok(jobs);
}

fn run_from_job(
    job: &Job,
    mut writer: Writer<File>,
    ctx: Arc<CudaContext>,
    stream: Arc<cuda_core::Stream>,
) -> Result<Writer<File>, Box<dyn std::error::Error>> {
    if job.update_chance == 0.0 {
        // return early
        Ok(writer)
    } else {
        // normalize wanted generations with update chance so we get the amount of updates we want
        let generations = (job.generations as f64 / job.update_chance) as usize;

        // load CUDA module
        let module: LoadedModule = unsafe { kernels::load(&ctx)? };

        /* writer.write_record([
            "id",
            "seed",
            "trial",
            "height",
            "width",
            "fill_chance",
            "update_chance"
            "generations",
            "wrap",
            "time",
            "surived",
        ])?; */
        let wrap = match job.wrap {
            false => boarder_style::NonWrap,
            true => boarder_style::Wrap,
        };
        for trial in 0..job.trials {
            let id = Uuid::new_v4();

            let timer = Instant::now();
            let mut end_alive: usize = 0;
            let mut end_inactive: usize = 0;

            let mut board = gpuboard::GpuBoard::new_random(
                job.width,
                job.height,
                wrap.clone(),
                job.fill_chance,
                job.survival_chance,
                job.update_chance,
            );

            // set rng
            let seed: u64 = rng().random();

            // run updates
            board.update_cuda(stream.clone(), module.clone(), seed, generations)?;

            end_alive = board.board.iter().filter(|value| **value == 16).count();
            end_inactive = board.board.iter().filter(|value| **value == 1).count();

            let time = timer.elapsed();

            let data = CsvData {
                id: id.to_string(),
                trial: trial,
                height: job.height,
                width: job.width,
                fill_chance: job.fill_chance,
                update_chance: job.update_chance,
                generations: job.generations,
                wrap: job.wrap,
                time: time.as_secs_f64(),
                alive: end_alive,
                inactive: end_inactive,
                survival_chance: job.survival_chance,
            };
            //println!("{:?}", data);
            writer.serialize(data)?;
        }
        Ok(writer)
    }
}

fn wait() {
    let mut stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    write!(stdout, "Press any key to continue...").unwrap();
    stdout.flush().unwrap();
    let _ = std::io::Read::read(&mut stdin, &mut [0u8]).unwrap();
}
fn main() -> Result<(), Box<dyn Error>> {
    /* let args = Args::parse();
    let width = args.width;
    let height = args.height;
    let p = args.fill_chance; */
    let job_name: Vec<String> = env::args().collect();

    let jobs: Vec<Job> = load_jobs(job_name[1].clone()).unwrap();
    let time_overall = Instant::now();
    println!("running {} jobs from {}", jobs.len(), job_name[1]);
    let bar = ProgressBar::new(jobs.len() as u64);

    // setup writer
    let mut path = std::env::current_dir()?;
    path.push("simulation_results");
    std::fs::create_dir_all(&path)?;
    std::env::set_current_dir(path)?;
    let mut date = chrono::Utc::now().date_naive().to_string();
    let time = chrono::Utc::now().timestamp().to_string();
    date.push_str("-");
    date.push_str(&time);
    date.push_str(".csv");

    //println!("{}", date);
    let mut writer = Writer::from_path(date)?;
    //boot kernel
    let ctx: Arc<CudaContext> = CudaContext::new(0)?;
    let stream: Arc<cuda_core::Stream> = ctx.default_stream();

    for job in jobs {
        writer = run_from_job(&job, writer, ctx.clone(), stream.clone()).unwrap();
        writer.flush()?;
        bar.inc(1);
    }
    let elapsed = time_overall.elapsed();
    println!("took {:?} seconds", elapsed);
    print!("\x07");
    let _ = std::io::stdout().flush();
    //wait();
    Ok(())
}
