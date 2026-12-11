use std::borrow::Cow;

use kdtree::KdTree;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{
    error::Error,
    knn_search::{IsKnnSearch, KnnIndex, NeighborIndices},
    LoopFloat,
};

/// Type alias for distance function
/// Due to the kdtree implementation we can not return a Error in case the dimensions do not match
///
#[allow(type_alias_bounds)]
pub type DistanceFn<F: LoopFloat> = fn(&[F], &[F]) -> F;

/// Manhattan distance
///
/// # Arguments
/// * `a` - First point
/// * `b` - Second point
///
pub fn manhattan<F: LoopFloat>(a: &[F], b: &[F]) -> F {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x - *y).abs())
        .fold(F::zero(), ::std::ops::Add::add)
}

/// Euclidean distance
///
/// # Arguments
/// * `a` - First point
/// * `b` - Second point
///
pub fn euclidean<F: LoopFloat>(a: &[F], b: &[F]) -> F {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x - *y).powi(2))
        .fold(F::zero(), ::std::ops::Add::add)
        .sqrt()
}

pub struct KdTreeSearch<T: LoopFloat> {
    distance_fn: DistanceFn<T>,
}

impl<F> KdTreeSearch<F>
where
    F: LoopFloat,
{
    pub fn new(distance_fn: DistanceFn<F>) -> Self {
        KdTreeSearch { distance_fn }
    }
}

impl<F> IsKnnSearch<F> for KdTreeSearch<F>
where
    F: LoopFloat,
{
    fn pdists(
        &self,
        dim: usize,
        points: Vec<Cow<'_, [F]>>,
        k: usize,
        lambda: u8,
    ) -> Result<(Vec<F>, NeighborIndices), Error> {
        let k_float = F::from(k)
            .ok_or_else(|| Error::CastingError(format!("Could not convert `{}` to Float.", k)))?;
        let lamdba_float = F::from(lambda).ok_or_else(|| {
            Error::CastingError(format!("Could not convert `{}` to Float.", lambda))
        })?;

        // Build the KDTree, then for every point derive its probabilistic distance (pdist) and the
        // indices of its k nearest neighbors in one pass. Distances are only needed transiently to
        // compute sigma, so we never store a (distance, index) pair per neighbor - only the index
        // survives, which the PLOF step below needs to look up other points' pdists. The tree and
        // `points` are both dropped at the end of this block since nothing after it needs the point
        // coordinates - this matters for `PointSource` impls that had to gather (rather than borrow)
        // their data, where `points` can be a full extra N*dim copy.
        // The per-point queries are independent (each only reads the already-built, shared tree), so
        // with the `parallel` feature they run on a rayon thread pool; results are collected back in
        // point order either way.
        let mut tree = KdTree::new(dim);
        for (idx, point) in points.iter().enumerate() {
            tree.add(point.as_ref(), idx)?;
        }

        let query = |point_idx: usize, point: &Cow<'_, [F]>| -> Result<(F, Vec<usize>), Error> {
            // kdtree::nearest includes the point itself, so we query k + 1 and filter it out below
            let neighbors = tree.nearest(point.as_ref(), k + 1, &self.distance_fn)?;

            let mut sum_sq = F::zero();
            let mut indices = Vec::with_capacity(k);
            for (dist, idx) in neighbors {
                if *idx == point_idx {
                    continue;
                }
                sum_sq += dist.powi(2);
                indices.push(*idx);
            }

            Ok(((sum_sq / k_float).sqrt() * lamdba_float, indices))
        };

        #[cfg(feature = "parallel")]
        let results = points
            .par_iter()
            .enumerate()
            .map(|(point_idx, point)| query(point_idx, point))
            .collect::<Result<Vec<_>, Error>>()?;
        #[cfg(not(feature = "parallel"))]
        let results = points
            .iter()
            .enumerate()
            .map(|(point_idx, point)| query(point_idx, point))
            .collect::<Result<Vec<_>, Error>>()?;

        // Each point always has exactly k neighbors (the point itself is always its own nearest
        // neighbor, so filtering it out of the k + 1 results above always leaves k), so the
        // per-point index lists can be flattened into one contiguous, fixed-stride buffer instead
        // of N separately-allocated Vecs - one allocation instead of N, and the k-length rows sit
        // next to each other in memory for the PLOF pass later.
        if NeighborIndices::fits_u32(results.len()) {
            let (pdists, indices) = flatten::<F, u32>(results, k);
            Ok((pdists, NeighborIndices::U32(indices)))
        } else {
            let (pdists, indices) = flatten::<F, u64>(results, k);
            Ok((pdists, NeighborIndices::U64(indices)))
        }
    }
}

/// Split the per-point results into the pdists and one flat index buffer of type `I`
fn flatten<F, I: KnnIndex>(results: Vec<(F, Vec<usize>)>, k: usize) -> (Vec<F>, Vec<I>) {
    let mut pdists = Vec::with_capacity(results.len());
    let mut indices = Vec::with_capacity(results.len() * k);
    for (pdist, row) in results {
        pdists.push(pdist);
        indices.extend(row.into_iter().map(I::from_usize));
    }
    (pdists, indices)
}

impl<F> Default for KdTreeSearch<F>
where
    F: LoopFloat,
{
    fn default() -> Self {
        KdTreeSearch::new(manhattan)
    }
}
