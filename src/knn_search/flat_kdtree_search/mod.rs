//! [`IsKnnSearch`] based on a flat, bulk-built kd-tree.
//!
//! Points live in one column-major buffer in tree order (left subtree, right subtree), so there is
//! no per-node allocation or pointer chasing, and a block of consecutive points is contiguous in
//! every coordinate column (the metric can vectorize across it). The tree is implicit: the range
//! `[lo, hi)` is split at `mid = lo + (hi - lo) / 2` into `[lo, mid)` (coordinates <= the split
//! value) and `[mid, hi)` (coordinates >= the split value). The split dimension and value of the
//! node are stored at index `mid`. Ranges of at most `LEAF` points are leaves, so every point
//! lives in a leaf and is scanned in blocks.
//!
//! The distance is a [`Metric`](metric::Metric) bound to the search, see the [`metric`] module.

pub mod metric;

use std::borrow::Cow;
use std::marker::PhantomData;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::error::Error;
use crate::knn_search::{IsKnnSearch, KnnIndex, NeighborIndices};
use crate::LoopFloat;
use metric::{Manhattan, Metric};

const LEAF: usize = 24;
/// Number of consecutive points of a leaf that are queried together (at most `LEAF`). Larger
/// groups share one traversal but were slower in practice.
const GROUP: usize = 1;
#[cfg(feature = "parallel")]
const PAR_BUILD_MIN: usize = 32 * 1024;

/// Total order on floats (NaN sorts last), required by `select_nth_unstable_by`
fn cmp_floats<F: LoopFloat>(a: F, b: F) -> std::cmp::Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

fn join<A: FnOnce() + Send, B: FnOnce() + Send>(len: usize, a: A, b: B) {
    #[cfg(feature = "parallel")]
    if len >= PAR_BUILD_MIN {
        rayon::join(a, b);
        return;
    }
    let _ = len;
    a();
    b();
}

/// Exact k-nearest-neighbour search on a flat kd-tree with a generic [`Metric`].
///
/// The metric has to be L_p-style, see [`Metric`] for what that means. With the `parallel`
/// feature the tree build and the queries run on a rayon thread pool.
pub struct FlatKdTreeSearch<M> {
    metric: M,
}

impl<M> FlatKdTreeSearch<M> {
    /// # Arguments
    /// * `metric` - The [`Metric`] to use, e.g. [`Manhattan`]
    pub fn new(metric: M) -> Self {
        Self { metric }
    }
}

impl Default for FlatKdTreeSearch<Manhattan> {
    fn default() -> Self {
        Self::new(Manhattan)
    }
}

impl<F, M> IsKnnSearch<F> for FlatKdTreeSearch<M>
where
    F: LoopFloat,
    M: Metric<F>,
{
    fn pdists(
        &self,
        dim: usize,
        points: Vec<Cow<'_, [F]>>,
        k: usize,
        lambda: u8,
    ) -> Result<(Vec<F>, NeighborIndices), Error> {
        self.pdists_grouped(dim, points, k, lambda, GROUP)
    }
}

impl<M> FlatKdTreeSearch<M> {
    /// [`IsKnnSearch::pdists`] querying `group` neighbouring points of a leaf together
    /// (`1..=LEAF`); picks the index type from the number of points.
    fn pdists_grouped<F>(
        &self,
        dim: usize,
        points: Vec<Cow<'_, [F]>>,
        k: usize,
        lambda: u8,
        group: usize,
    ) -> Result<(Vec<F>, NeighborIndices), Error>
    where
        F: LoopFloat,
        M: Metric<F>,
    {
        if NeighborIndices::fits_u32(points.len()) {
            let (pdists, indices) = self.pdists_with::<F, u32>(dim, points, k, lambda, group)?;
            Ok((pdists, NeighborIndices::U32(indices)))
        } else {
            let (pdists, indices) = self.pdists_with::<F, u64>(dim, points, k, lambda, group)?;
            Ok((pdists, NeighborIndices::U64(indices)))
        }
    }

    /// The search with the neighbour index type `I`; the caller guarantees that `I` can address
    /// all points.
    fn pdists_with<F, I>(
        &self,
        dim: usize,
        points: Vec<Cow<'_, [F]>>,
        k: usize,
        lambda: u8,
        group: usize,
    ) -> Result<(Vec<F>, Vec<I>), Error>
    where
        F: LoopFloat,
        I: KnnIndex,
        M: Metric<F>,
    {
        assert!((1..=LEAF).contains(&group));
        let n = points.len();
        if n == 0 || dim == 0 {
            return Err(Error::EmptyInput);
        }
        if k == 0 || k >= n {
            return Err(Error::InvalidK { k, n });
        }
        let k_float = F::from(k)
            .ok_or_else(|| Error::CastingError(format!("Could not convert `{}` to Float.", k)))?;
        let lambda_float = F::from(lambda).ok_or_else(|| {
            Error::CastingError(format!("Could not convert `{}` to Float.", lambda))
        })?;

        // Gather every point into one flat buffer; the borrowed points are not needed afterwards
        let mut coords: Vec<F> = Vec::with_capacity(n * dim);
        for (row, point) in points.iter().enumerate() {
            if point.len() != dim {
                return Err(Error::DimensionMismatch {
                    expected: dim,
                    found: point.len(),
                    row,
                });
            }
            coords.extend_from_slice(point);
        }
        drop(points);

        let tree: FlatTree<F, I> = FlatTree::new(coords, dim);
        let metric = &self.metric;

        // Query groups in tree order (spatially coherent) and write every point's neighbours
        // straight into its input-order row.
        let mut groups = Vec::new();
        collect_groups(0, n, group, &mut groups);

        let mut indices = vec![I::default(); n * k];
        let mut tree_pdists = vec![F::zero(); n];
        {
            let rows = SharedSlice::new(&mut indices);
            let pdists = SharedSlice::new(&mut tree_pdists);
            let run = |state: &mut GroupState<F, I>, &(lo, hi): &(usize, usize)| {
                tree.knn_group(lo, hi, k, metric, state);
                // SAFETY: groups partition the tree positions and `tree.ids` is a permutation, so
                // every tree position maps to a distinct input row / pdist slot and no two groups
                // ever write the same memory.
                let pdists = unsafe { pdists.range(lo, hi - lo) };
                for (j, pdist) in pdists.iter_mut().enumerate() {
                    let row = unsafe { rows.range(tree.ids[lo + j].to_usize() * k, k) };
                    let mut sum_sq = F::zero();
                    for (slot, (key, idx)) in row.iter_mut().zip(&state.best[j]) {
                        sum_sq += metric.key_to_sq_dist(*key);
                        *slot = tree.ids[idx.to_usize()];
                    }
                    *pdist = (sum_sq / k_float).sqrt() * lambda_float;
                }
            };

            #[cfg(feature = "parallel")]
            groups
                .par_iter()
                .with_min_len(4)
                .for_each_init(|| GroupState::new(k, dim), run);
            #[cfg(not(feature = "parallel"))]
            {
                let mut state = GroupState::new(k, dim);
                for group in &groups {
                    run(&mut state, group);
                }
            }
        }

        let mut pdists = vec![F::zero(); n];
        for (pos, pdist) in tree_pdists.into_iter().enumerate() {
            pdists[tree.ids[pos].to_usize()] = pdist;
        }

        Ok((pdists, indices))
    }
}

/// Query groups in tree order: every leaf range in chunks of `group` points. Together they
/// partition `[lo, hi)`.
fn collect_groups(lo: usize, hi: usize, group: usize, out: &mut Vec<(usize, usize)>) {
    let len = hi - lo;
    if len <= LEAF {
        out.extend((lo..hi).step_by(group).map(|a| (a, (a + group).min(hi))));
        return;
    }
    let mid = lo + len / 2;
    collect_groups(lo, mid, group, out);
    collect_groups(mid, hi, group, out);
}

/// Lets parallel workers write disjoint ranges of one buffer.
struct SharedSlice<'a, E> {
    ptr: *mut E,
    len: usize,
    _buf: PhantomData<&'a mut [E]>,
}

// SAFETY: access is only through `range`, whose contract forbids overlapping access.
unsafe impl<E: Send> Send for SharedSlice<'_, E> {}
unsafe impl<E: Send> Sync for SharedSlice<'_, E> {}

impl<'a, E> SharedSlice<'a, E> {
    fn new(buf: &'a mut [E]) -> Self {
        Self {
            ptr: buf.as_mut_ptr(),
            len: buf.len(),
            _buf: PhantomData,
        }
    }

    /// # Safety
    /// No other reference to any element of `start..start + len` may exist while the returned
    /// slice is alive.
    #[allow(clippy::mut_from_ref)]
    unsafe fn range(&self, start: usize, len: usize) -> &mut [E] {
        assert!(start + len <= self.len);
        std::slice::from_raw_parts_mut(self.ptr.add(start), len)
    }
}

struct FlatTree<F, I> {
    n: usize,
    dim: usize,
    /// Column-major coordinates in tree order: coordinate `d` of position `i` is `cols[d * n + i]`
    cols: Vec<F>,
    /// Tree position -> input index
    ids: Vec<I>,
    /// Split dimension of the node at each position (only meaningful for inner nodes)
    split_dims: Vec<u16>,
    /// Split value of the node at each position (only meaningful for inner nodes)
    split_vals: Vec<F>,
}

fn build_rec<F: LoopFloat, I: KnnIndex>(
    perm: &mut [I],
    split_dims: &mut [u16],
    split_vals: &mut [F],
    coords: &[F],
    dim: usize,
) {
    let len = perm.len();
    if len <= LEAF {
        return;
    }

    // Split on the dimension with the widest spread
    let mut best_dim = 0;
    let mut best_spread = F::neg_infinity();
    for d in 0..dim {
        let (mut lo, mut hi) = (F::infinity(), F::neg_infinity());
        for &p in perm.iter() {
            let v = coords[p.to_usize() * dim + d];
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if hi - lo > best_spread {
            best_spread = hi - lo;
            best_dim = d;
        }
    }

    let mid = len / 2;
    perm.select_nth_unstable_by(mid, |a, b| {
        cmp_floats(
            coords[a.to_usize() * dim + best_dim],
            coords[b.to_usize() * dim + best_dim],
        )
    });
    split_dims[mid] = best_dim as u16;
    split_vals[mid] = coords[perm[mid].to_usize() * dim + best_dim];

    let (pl, pr) = perm.split_at_mut(mid);
    let (dl, dr) = split_dims.split_at_mut(mid);
    let (vl, vr) = split_vals.split_at_mut(mid);
    join(
        len,
        || build_rec(pl, dl, vl, coords, dim),
        || build_rec(pr, dr, vr, coords, dim),
    );
}

impl<F: LoopFloat, I: KnnIndex> FlatTree<F, I> {
    /// `coords`: row-major, `n * dim` values
    fn new(coords: Vec<F>, dim: usize) -> Self {
        let n = coords.len() / dim;
        let mut ids: Vec<I> = (0..n).map(I::from_usize).collect();
        let mut split_dims = vec![0u16; n];
        let mut split_vals = vec![F::zero(); n];
        build_rec(&mut ids, &mut split_dims, &mut split_vals, &coords, dim);

        let mut cols = vec![F::zero(); coords.len()];
        let fill = |(d, col): (usize, &mut [F])| {
            for (dst, id) in col.iter_mut().zip(&ids) {
                *dst = coords[id.to_usize() * dim + d];
            }
        };
        #[cfg(feature = "parallel")]
        cols.par_chunks_mut(n).enumerate().for_each(fill);
        #[cfg(not(feature = "parallel"))]
        cols.chunks_mut(n).enumerate().for_each(fill);

        Self {
            n,
            dim,
            cols,
            ids,
            split_dims,
            split_vals,
        }
    }

    /// k nearest neighbours of the points at tree positions `lo..hi` (themselves excluded),
    /// ascending by key, left in `state.best[j]` as `(key, tree position)` for point `lo + j`.
    fn knn_group<M: Metric<F>>(
        &self,
        lo: usize,
        hi: usize,
        k: usize,
        metric: &M,
        state: &mut GroupState<F, I>,
    ) {
        let m = hi - lo;
        let dim = self.dim;
        debug_assert!(m <= LEAF);

        for d in 0..dim {
            let col = &self.cols[d * self.n..(d + 1) * self.n];
            let (mut bmin, mut bmax) = (F::infinity(), F::neg_infinity());
            for j in 0..m {
                let v = col[lo + j];
                state.qs[j * dim + d] = v;
                bmin = bmin.min(v);
                bmax = bmax.max(v);
            }
            state.bmin[d] = bmin;
            state.bmax[d] = bmax;
        }
        for j in 0..m {
            state.best[j].clear();
            state.kth[j] = F::infinity();
        }
        state.worst = F::infinity();
        state.off.fill(F::zero());

        let mut ctx = Ctx {
            tree: self,
            metric,
            glo: lo,
            m,
            k,
            state,
        };
        ctx.search(0, self.n);
    }
}

struct GroupState<F, I> {
    /// Query points of the group, row-major (`m * dim`)
    qs: Vec<F>,
    /// Bounding box of the group
    bmin: Vec<F>,
    bmax: Vec<F>,
    /// Per query: the best neighbours so far, ascending by key
    best: Vec<Vec<(F, I)>>,
    /// Per query: key of the k-th best (infinity while fewer than k are known)
    kth: Vec<F>,
    /// Largest `kth` of the group
    worst: F,
    /// Per dimension: lower bound of the distance from the group to the current cell (only used
    /// for metrics with `AXIS_SUM`)
    off: Vec<F>,
    /// Keys of one candidate block
    block: Vec<F>,
    scratch: Vec<F>,
}

impl<F: LoopFloat, I> GroupState<F, I> {
    fn new(k: usize, dim: usize) -> Self {
        Self {
            qs: vec![F::zero(); LEAF * dim],
            bmin: vec![F::zero(); dim],
            bmax: vec![F::zero(); dim],
            best: (0..LEAF).map(|_| Vec::with_capacity(k + 1)).collect(),
            kth: vec![F::infinity(); LEAF],
            worst: F::infinity(),
            off: vec![F::zero(); dim],
            block: vec![F::zero(); LEAF],
            scratch: vec![F::zero(); dim],
        }
    }
}

struct Ctx<'a, F, I, M> {
    tree: &'a FlatTree<F, I>,
    metric: &'a M,
    /// First tree position of the query group and its size
    glo: usize,
    m: usize,
    k: usize,
    state: &'a mut GroupState<F, I>,
}

impl<F: LoopFloat, I: KnnIndex, M: Metric<F>> Ctx<'_, F, I, M> {
    /// Evaluate the candidate block `lo..hi` (at most `LEAF` points) for every query of the group
    #[inline(always)]
    fn scan(&mut self, lo: usize, hi: usize) {
        let dim = self.tree.dim;
        let blen = hi - lo;
        let st = &mut *self.state;
        for j in 0..self.m {
            let qpos = self.glo + j;
            let q = &st.qs[j * dim..(j + 1) * dim];
            let block = &mut st.block[..blen];
            self.metric
                .key_block(q, &self.tree.cols, self.tree.n, lo, block, &mut st.scratch);

            let kth = st.kth[j];
            if !block.iter().any(|key| *key < kth) {
                continue;
            }
            let best = &mut st.best[j];
            for (c, key) in block.iter().enumerate() {
                let cand = lo + c;
                // `kth` is infinity until k neighbours are known, so this also admits the first k
                if cand != qpos && *key < st.kth[j] {
                    let pos = best.partition_point(|e| e.0 <= *key);
                    best.insert(pos, (*key, I::from_usize(cand)));
                    if best.len() > self.k {
                        best.pop();
                    }
                    if best.len() == self.k {
                        st.kth[j] = best[self.k - 1].0;
                    }
                }
            }
        }
        st.worst = st.kth[..self.m]
            .iter()
            .fold(F::neg_infinity(), |a, b| a.max(*b));
    }

    fn search(&mut self, lo: usize, hi: usize) {
        let len = hi - lo;
        if len <= LEAF {
            self.scan(lo, hi);
            return;
        }
        let mid = lo + len / 2;
        let d = self.tree.split_dims[mid] as usize;
        let split = self.tree.split_vals[mid];
        let (bmin, bmax) = (self.state.bmin[d], self.state.bmax[d]);

        // Visit the side containing the group's center first. The far side can only hold points
        // whose key is at least the axis key of the gap between the group's bounding box and the
        // splitting plane (zero if the box straddles it).
        let two = F::one() + F::one();
        let go_left_first = (bmin + bmax) / two < split;
        let (near, far, gap) = if go_left_first {
            ((lo, mid), (mid, hi), (split - bmax).max(F::zero()))
        } else {
            ((mid, hi), (lo, mid), (bmin - split).max(F::zero()))
        };
        self.search(near.0, near.1);

        if M::AXIS_SUM {
            // The far cell is at least `gap` away in this dimension (and at least as far as the
            // cell we are in already), plus whatever the other dimensions contribute
            let old = self.state.off[d];
            let new = gap.max(old);
            self.state.off[d] = new;
            let bound = self
                .state
                .off
                .iter()
                .fold(F::zero(), |acc, o| acc + self.metric.axis_key(*o));
            if bound < self.state.worst {
                self.search(far.0, far.1);
            }
            self.state.off[d] = old;
        } else if self.metric.axis_key(gap) < self.state.worst {
            self.search(far.0, far.1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metric::Euclidean;

    const LAMBDA: u8 = 3;

    fn manhattan(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
    }

    fn euclidean(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    fn cows(points: &[Vec<f64>]) -> Vec<Cow<'_, [f64]>> {
        points.iter().map(|p| Cow::Borrowed(p.as_slice())).collect()
    }

    fn run<M: Metric<f64>>(
        points: &[Vec<f64>],
        metric: M,
        k: usize,
        group: usize,
    ) -> Result<(Vec<f64>, NeighborIndices), Error> {
        FlatKdTreeSearch::new(metric).pdists_grouped(
            points[0].len(),
            cows(points),
            k,
            LAMBDA,
            group,
        )
    }

    /// Small-integer coordinates (lots of ties and exact duplicates) in `dim` dimensions
    fn tied_points(n: usize, dim: usize) -> Vec<Vec<f64>> {
        let mut state = 99u64;
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((state >> 33) % 12) as f64
                    })
                    .collect()
            })
            .collect()
    }

    fn random_points(n: usize, dim: usize) -> Vec<Vec<f64>> {
        let mut state = 5u64;
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (state >> 11) as f64 / (1u64 << 53) as f64
                    })
                    .collect()
            })
            .collect()
    }

    /// pdist of point `i` from its sorted distances to all other points
    fn expected_pdist(sorted: &[f64], k: usize) -> f64 {
        let sum_sq: f64 = sorted[..k].iter().map(|d| d * d).sum();
        (sum_sq / k as f64).sqrt() * LAMBDA as f64
    }

    /// Checks the result against an O(N^2) reference. Ties may be broken differently, so the
    /// neighbours are validated by distance rather than by index.
    fn check(
        points: &[Vec<f64>],
        k: usize,
        (pdists, indices): &(Vec<f64>, NeighborIndices),
        dist: fn(&[f64], &[f64]) -> f64,
    ) {
        let n = points.len();
        assert_eq!(indices.len(), n * k);
        assert_eq!(pdists.len(), n);
        for i in 0..n {
            let mut all: Vec<f64> = (0..n)
                .filter(|&j| j != i)
                .map(|j| dist(&points[i], &points[j]))
                .collect();
            all.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let expected = expected_pdist(&all, k);
            assert!(
                (pdists[i] - expected).abs() <= 1e-9 * expected.max(1.0),
                "k={k} point {i}: {} vs {expected}",
                pdists[i]
            );

            // The returned indices must be k distinct non-self points whose distances add up
            let row: Vec<usize> = (i * k..(i + 1) * k).map(|pos| indices.get(pos)).collect();
            let mut seen = row.clone();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), k, "point {i}: duplicate neighbours");
            assert!(!row.contains(&i), "point {i} is its own neighbour");
            let mut from_rows: Vec<f64> =
                row.iter().map(|&j| dist(&points[i], &points[j])).collect();
            from_rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let from_rows = expected_pdist(&from_rows, k);
            assert!((from_rows - expected).abs() <= 1e-9 * expected.max(1.0));
        }
    }

    #[test]
    fn matches_reference_manhattan() {
        for dim in [3, 4] {
            let points = tied_points(700, dim);
            for k in [1, 7, 60, 699] {
                for group in [1, 5, LEAF] {
                    let result = run(&points, Manhattan, k, group).unwrap();
                    check(&points, k, &result, manhattan);
                }
            }
        }
    }

    #[test]
    fn matches_reference_euclidean() {
        let points = tied_points(700, 3);
        for k in [1, 7, 60] {
            for group in [1, 8] {
                let result = run(&points, Euclidean, k, group).unwrap();
                check(&points, k, &result, euclidean);
            }
        }
    }

    /// The Chebyshev example from the [`Metric`] docs, which has `AXIS_SUM = false`
    struct Chebyshev;

    fn chebyshev(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    impl Metric<f64> for Chebyshev {
        fn key(&self, a: &[f64], b: &[f64]) -> f64 {
            chebyshev(a, b)
        }
        fn axis_key(&self, delta: f64) -> f64 {
            delta.abs()
        }
        fn key_to_sq_dist(&self, key: f64) -> f64 {
            key * key
        }
    }

    #[test]
    fn custom_non_axis_sum_metric_matches_reference() {
        let points = tied_points(700, 3);
        for k in [1, 7, 60] {
            let result = run(&points, Chebyshev, k, 1).unwrap();
            check(&points, k, &result, chebyshev);
        }
    }

    #[cfg(feature = "kdtree")]
    #[test]
    fn matches_kdtree_search_on_distinct_points() {
        use crate::knn_search::kdtree_search::{manhattan as manhattan_fn, KdTreeSearch};

        let points = (0..400)
            .map(|i| {
                let x = i as f64;
                vec![
                    (x * 0.37).sin() * 10.0 + x * 0.01,
                    (x * 0.91).cos() * 7.0,
                    x * 0.003,
                ]
            })
            .collect::<Vec<_>>();
        let (pa, ia) = run(&points, Manhattan, 25, 1).unwrap();
        let (pb, ib) = KdTreeSearch::new(manhattan_fn)
            .pdists(3, cows(&points), 25, LAMBDA)
            .unwrap();
        assert_eq!(ia, ib);
        for (x, y) in pa.iter().zip(&pb) {
            assert!((x - y).abs() <= 1e-9 * x.max(1.0));
        }
    }

    #[cfg(feature = "kdtree")]
    #[test]
    fn full_pipeline_matches_kdtree_search() {
        use crate::knn_search::kdtree_search::KdTreeSearch;
        let points = random_points(2000, 3);
        let kd = crate::local_outlier_probabilities(
            &points,
            20,
            3,
            Some(Box::new(KdTreeSearch::default())),
        )
        .unwrap();
        let flat = crate::local_outlier_probabilities(&points, 20, 3, None).unwrap();
        for (a, b) in kd.iter().zip(&flat) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    #[test]
    fn index_types_give_identical_results() {
        let points = tied_points(500, 4);
        let search = FlatKdTreeSearch::new(Manhattan);
        let (p32, i32s) = search
            .pdists_with::<f64, u32>(4, cows(&points), 12, LAMBDA, 1)
            .unwrap();
        let (p64, i64s) = search
            .pdists_with::<f64, u64>(4, cows(&points), 12, LAMBDA, 1)
            .unwrap();
        assert_eq!(p32, p64);
        assert!(i32s.iter().zip(&i64s).all(|(a, b)| *a as u64 == *b));
    }

    #[test]
    fn picks_u32_for_realistic_sizes() {
        let points = tied_points(100, 3);
        let (_, indices) = run(&points, Manhattan, 5, 1).unwrap();
        assert!(matches!(indices, NeighborIndices::U32(_)));
        assert!(NeighborIndices::fits_u32(u32::MAX as usize));
        assert!(!NeighborIndices::fits_u32(u32::MAX as usize + 1));
    }

    /// Every inner node splits its range along `split_dims`: left <= split <= right
    fn check_range(tree: &FlatTree<f64, u32>, lo: usize, hi: usize) {
        let len = hi - lo;
        if len <= LEAF {
            return;
        }
        let mid = lo + len / 2;
        let d = tree.split_dims[mid] as usize;
        let col = &tree.cols[d * tree.n..(d + 1) * tree.n];
        let split = tree.split_vals[mid];
        assert!(col[lo..mid].iter().all(|v| *v <= split), "left of {mid}");
        assert!(col[mid..hi].iter().all(|v| *v >= split), "right of {mid}");
        check_range(tree, lo, mid);
        check_range(tree, mid, hi);
    }

    #[test]
    fn large_tree_is_valid() {
        // large enough to exercise deep trees and the parallel build
        let (n, dim) = (300_000, 4);
        let points = random_points(n, dim);
        let coords: Vec<f64> = points.iter().flatten().copied().collect();
        let tree: FlatTree<f64, u32> = FlatTree::new(coords, dim);

        let mut seen = tree.ids.clone();
        seen.sort_unstable();
        assert!(seen.iter().enumerate().all(|(i, id)| i == id.to_usize()));
        for (pos, id) in tree.ids.iter().enumerate() {
            for d in 0..dim {
                assert_eq!(tree.cols[d * n + pos], points[id.to_usize()][d]);
            }
        }
        check_range(&tree, 0, n);
    }

    #[test]
    fn large_search_matches_reference_on_samples() {
        let (n, k) = (150_000, 7);
        let points = random_points(n, 4);
        let (pdists, _) = run(&points, Manhattan, k, 1).unwrap();
        for i in (0..n).step_by(n / 40) {
            let mut all: Vec<f64> = (0..n)
                .filter(|&j| j != i)
                .map(|j| manhattan(&points[i], &points[j]))
                .collect();
            all.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let expected = expected_pdist(&all, k);
            assert!((pdists[i] - expected).abs() <= 1e-9 * expected.max(1.0));
        }
    }

    #[test]
    fn rejects_invalid_input() {
        let points = tied_points(10, 3);
        for k in [0, 10, 11] {
            assert!(matches!(
                run(&points, Manhattan, k, 1),
                Err(Error::InvalidK { .. })
            ));
        }
        assert!(run(&points, Manhattan, 9, 1).is_ok());

        let search = FlatKdTreeSearch::default();
        assert!(matches!(
            search.pdists(3, Vec::<Cow<[f64]>>::new(), 1, LAMBDA),
            Err(Error::EmptyInput)
        ));
        let ragged = vec![vec![0.0, 1.0], vec![0.0], vec![1.0, 1.0]];
        assert!(matches!(
            search.pdists(2, cows(&ragged), 1, LAMBDA),
            Err(Error::DimensionMismatch { row: 1, .. })
        ));
    }
}
