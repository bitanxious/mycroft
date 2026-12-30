#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names
)]

mod block;
mod coder;
mod network;
mod range;
mod tables;

pub use block::{BlockStart, Edges};
pub use coder::{Coder, HeaderError, Stage};
pub use tables::{Knowledge, TableError};
