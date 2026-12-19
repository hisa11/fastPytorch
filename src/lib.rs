//! fastPytorch (`fpt`): a fused, statically planned inference runtime.
//!
//! Pipeline:  builder (primitive SoA graph)  ->  fusion (kernel IR)
//!            ->  planner (liveness + offset assignment in one arena)
//!            ->  exec (pre-resolved command list, persistent thread team)
#![allow(unused_unsafe)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

pub mod arena;
pub mod builder;
pub mod configs;
pub mod cpu;
pub mod exec;
pub mod fusion;
pub mod gpu;
pub mod ir;
pub mod llm;
pub mod planner;
pub mod reference;
pub mod rng;
pub mod sys;
pub mod tensorfile;
pub mod train;
