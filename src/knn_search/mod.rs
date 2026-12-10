pub mod flat_kdtree_search;

#[cfg(feature = "kdtree")]
pub mod kdtree_search;

use std::borrow::Cow;

use crate::{error::Error, LoopFloat};

pub trait IsKnnSearch<F: LoopFloat> {
    fn pdists(
        &self,
        dim: usize,
        points: Vec<Cow<'_, [F]>>,
        k: usize,
        lambda: u8,
    ) -> Result<(Vec<F>, Vec<usize>), Error>;
}
