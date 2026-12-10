//! Distance metrics for the [`FlatKdTreeSearch`](super::FlatKdTreeSearch).
//!
//! A [`Metric`] works on a monotone *key* of the distance instead of the distance itself, which
//! lets e.g. the Euclidean metric skip the `sqrt` entirely. Metrics are generic parameters of the
//! search, so they inline into the hot loops (unlike a function pointer).
//!
//! Provided: [`Manhattan`] and [`Euclidean`]. See [`Metric`] for how to write your own.

use crate::LoopFloat;

/// Distance metric usable for the kd-tree search and pruning.
///
/// # What a valid metric is
///
/// The searches are kd-trees: they split space with axis-aligned planes and skip a whole region
/// when it cannot contain a closer point than the current k-th neighbour. That only works for
/// distances that are *built from the per-coordinate differences* `a[d] - b[d]` and grow when any
/// of those differences grows. The Minkowski (L_p) family has this property:
///
/// ```text
/// dist(a, b) = ( sum_d |a[d] - b[d]|^p )^(1/p)
/// ```
///
/// `p = 1` is Manhattan, `p = 2` is Euclidean, and `p = infinity` is Chebyshev
/// (`max_d |a[d] - b[d]|`).
/// Distances that do not behave like this (cosine distance, Mahalanobis with off-diagonal terms,
/// Hamming on arbitrary encodings, ...) are **not** supported: the search would silently return
/// wrong neighbours.
///
/// # The key
///
/// To save work the search never needs the real distance, only a *key*: any value that increases
/// whenever the distance increases. For Euclidean the key is the squared distance (no `sqrt`),
/// for Manhattan the key is the distance. The key must be `0` for identical points.
///
/// # What to implement
///
/// * [`key`](Metric::key): the key between two points.
/// * [`axis_key`](Metric::axis_key): the key between two points that differ only in a single
///   coordinate, by `delta` (which may be negative). It must be non-decreasing in `|delta|` and
///   `0` at `0`. The search uses it to ask "how far is this splitting plane away?". For this to
///   be valid, a point on the far side of a plane must never have a smaller key than
///   `axis_key(distance to the plane)`; this holds for every L_p-style metric.
/// * [`key_to_sq_dist`](Metric::key_to_sq_dist): turns a key into the *squared real distance*.
///   LoOP needs the mean of the squared neighbour distances.
/// * [`AXIS_SUM`](Metric::AXIS_SUM) (optional, default `false`): set to `true` only if
///   `key(a, b)` is exactly the sum over coordinates of `axis_key(a[d] - b[d])`. Manhattan and
///   Euclidean are. Chebyshev is not (its key is a max). With `true` the search can add up the
///   per-axis plane distances for much tighter pruning, which is noticeably faster.
/// * [`key_block`](Metric::key_block) (optional): a vectorised batch version of `key`. Only
///   worth overriding for speed.
///
/// # Example: Chebyshev distance
///
/// ```
/// use local_outlier_probabilities::knn_search::flat_kdtree_search::metric::Metric;
///
/// struct Chebyshev;
///
/// impl Metric<f64> for Chebyshev {
///     // AXIS_SUM stays false: the key is a max over coordinates, not a sum.
///
///     // The key is the distance itself.
///     fn key(&self, a: &[f64], b: &[f64]) -> f64 {
///         a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
///     }
///
///     // Differing in one coordinate by `delta`: the max is just |delta|.
///     fn axis_key(&self, delta: f64) -> f64 {
///         delta.abs()
///     }
///
///     // The key is the real distance, so square it.
///     fn key_to_sq_dist(&self, key: f64) -> f64 {
///         key * key
///     }
/// }
/// ```
///
/// `axis_key` receives no axis index, so the same function is used for every coordinate. Per-axis
/// weights are therefore not expressible; scale the data before the search instead.
pub trait Metric<F: LoopFloat>: Sync {
    /// `true` if `key(a, b)` is the sum over all coordinates `d` of `axis_key(a[d] - b[d])`
    /// (true for Manhattan and Euclidean). The kd-tree search then prunes with the summed
    /// per-axis distances to a cell, which is much tighter than one axis at a time.
    const AXIS_SUM: bool = false;

    /// A key that increases monotonically with the distance between `a` and `b`
    fn key(&self, a: &[F], b: &[F]) -> F;

    /// The key of two points differing only by `delta` in one coordinate
    fn axis_key(&self, delta: F) -> F;

    /// The squared distance belonging to `key`
    fn key_to_sq_dist(&self, key: F) -> F;

    /// Keys between `q` and a block of `out.len()` consecutive points, written to `out`.
    ///
    /// The points are stored column-major: coordinate `d` of point `i` is `cols[d * n + i]`, and
    /// the block starts at point `lo`. `scratch` has `q.len()` elements. Implementations can
    /// override this with a loop that vectorizes across the block; the default gathers each point
    /// and calls [`Metric::key`].
    fn key_block(
        &self,
        q: &[F],
        cols: &[F],
        n: usize,
        lo: usize,
        out: &mut [F],
        scratch: &mut [F],
    ) {
        for (c, o) in out.iter_mut().enumerate() {
            for (d, s) in scratch.iter_mut().enumerate() {
                *s = cols[d * n + lo + c];
            }
            *o = self.key(q, scratch);
        }
    }
}

/// Manhattan (L1) distance. Key: the distance itself.
#[derive(Debug, Clone, Copy, Default)]
pub struct Manhattan;

impl<F: LoopFloat> Metric<F> for Manhattan {
    const AXIS_SUM: bool = true;

    #[inline(always)]
    fn key(&self, a: &[F], b: &[F]) -> F {
        debug_assert_eq!(a.len(), b.len());
        let mut sum = F::zero();
        for i in 0..a.len() {
            sum += (a[i] - b[i]).abs();
        }
        sum
    }

    #[inline(always)]
    fn axis_key(&self, delta: F) -> F {
        delta.abs()
    }

    #[inline(always)]
    fn key_to_sq_dist(&self, key: F) -> F {
        key * key
    }

    #[inline(always)]
    fn key_block(
        &self,
        q: &[F],
        cols: &[F],
        n: usize,
        lo: usize,
        out: &mut [F],
        _scratch: &mut [F],
    ) {
        out.fill(F::zero());
        for (d, qd) in q.iter().enumerate() {
            let col = &cols[d * n + lo..d * n + lo + out.len()];
            for (o, c) in out.iter_mut().zip(col) {
                *o += (*qd - *c).abs();
            }
        }
    }
}

/// Euclidean (L2) distance. Key: the squared distance (no `sqrt` needed).
#[derive(Debug, Clone, Copy, Default)]
pub struct Euclidean;

impl<F: LoopFloat> Metric<F> for Euclidean {
    const AXIS_SUM: bool = true;

    #[inline(always)]
    fn key(&self, a: &[F], b: &[F]) -> F {
        debug_assert_eq!(a.len(), b.len());
        let mut sum = F::zero();
        for i in 0..a.len() {
            let d = a[i] - b[i];
            sum += d * d;
        }
        sum
    }

    #[inline(always)]
    fn axis_key(&self, delta: F) -> F {
        delta * delta
    }

    #[inline(always)]
    fn key_to_sq_dist(&self, key: F) -> F {
        key
    }

    #[inline(always)]
    fn key_block(
        &self,
        q: &[F],
        cols: &[F],
        n: usize,
        lo: usize,
        out: &mut [F],
        _scratch: &mut [F],
    ) {
        out.fill(F::zero());
        for (d, qd) in q.iter().enumerate() {
            let col = &cols[d * n + lo..d * n + lo + out.len()];
            for (o, c) in out.iter_mut().zip(col) {
                let diff = *qd - *c;
                *o += diff * diff;
            }
        }
    }
}
