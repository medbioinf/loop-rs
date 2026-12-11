pub mod flat_kdtree_search;

#[cfg(feature = "kdtree")]
pub mod kdtree_search;

use std::borrow::Cow;

use crate::{error::Error, LoopFloat};

/// Integer type used to store a point index. Implemented for [`u32`] and [`u64`].
pub trait KnnIndex: Copy + Default + Send + Sync + 'static {
    /// Convert from a point index. The caller guarantees that `i` fits.
    fn from_usize(i: usize) -> Self;

    /// Convert to a point index
    fn to_usize(self) -> usize;
}

impl KnnIndex for u32 {
    #[inline(always)]
    fn from_usize(i: usize) -> Self {
        debug_assert!(i <= u32::MAX as usize);
        i as u32
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

impl KnnIndex for u64 {
    #[inline(always)]
    fn from_usize(i: usize) -> Self {
        i as u64
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

/// Neighbour indices of all points, row-major with `k` entries per point.
///
/// The search picks the smallest index type that can address all of its points: [`u32`] for up to
/// [`u32::MAX`] points, [`u64`] above that. This halves the memory of the neighbour lists for
/// every realistic input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NeighborIndices {
    U32(Vec<u32>),
    U64(Vec<u64>),
}

impl NeighborIndices {
    /// `true` if indices of `n` points fit into a [`u32`]
    pub fn fits_u32(n: usize) -> bool {
        n <= u32::MAX as usize
    }

    /// Total number of stored indices (`n * k`)
    pub fn len(&self) -> usize {
        match self {
            Self::U32(v) => v.len(),
            Self::U64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The index at `pos`
    pub fn get(&self, pos: usize) -> usize {
        match self {
            Self::U32(v) => v[pos].to_usize(),
            Self::U64(v) => v[pos].to_usize(),
        }
    }
}

pub trait IsKnnSearch<F: LoopFloat> {
    /// For every point: its probabilistic distance and the indices of its `k` nearest neighbours
    /// (see [`NeighborIndices`]; the implementation chooses the index type).
    fn pdists(
        &self,
        dim: usize,
        points: Vec<Cow<'_, [F]>>,
        k: usize,
        lambda: u8,
    ) -> Result<(Vec<F>, NeighborIndices), Error>;
}
