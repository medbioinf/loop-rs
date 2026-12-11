// Include readme in doc
#![doc = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md"))]

pub mod error;
pub mod knn_search;
pub mod point_source;

use std::borrow::Cow;
use std::fmt::Debug;
use std::iter::Sum;
use std::ops::AddAssign;

use num_traits::{Float, FloatConst};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{
    error::Error,
    knn_search::{flat_kdtree_search::FlatKdTreeSearch, IsKnnSearch, KnnIndex, NeighborIndices},
    point_source::PointSource,
};

pub trait LoopFloat: Float + FloatConst + AddAssign + Sum + Debug + Send + Sync + Sized {}
impl LoopFloat for f64 {}
impl LoopFloat for f32 {}

/// Local Outlier Probability (LoOP) according to
/// > Kriegel, H.-P.; Kröger, P.; Schubert, E. & Zimek, A. (2009),
/// > LoOP: local outlier probabilities.,
/// > in David Wai-Lok Cheung; Il-Yeol Song; Wesley W. Chu; Xiaohua Hu & Jimmy Lin, ed.,
/// > 'CIKM' , ACM, , pp. 1649-1652 .
///
/// # Arguments
/// * `data` - Any [`PointSource`], N points of M dimensions each (all points must have the
///   same dimension). A blanket impl covers `&[R] where R: AsRef<[T]>` (e.g. `&[Vec<F>]`) for free;
///   implement `PointSource` for your own wrapper to support other containers without converting them.
/// * `k` - Number of nearest neighbors to consider
/// * `lambda` - Scaling factor for the probabilistic set distance & Probabilistic Local Outlier (PLod)
/// * `distance_fn` - Optional distance function to use (default is Manhattan distance)
///
/// With the (default-on) `parallel` feature enabled, the per-point neighbor queries and PLOF
/// calculations run on a rayon thread pool. Disabling the feature (`--no-default-features`)
/// drops the `rayon` dependency entirely and runs both loops sequentially.
///
pub fn local_outlier_probabilities<F: LoopFloat, S>(
    data: &S,
    k: usize,
    lambda: u8,
    knn_search: Option<Box<dyn IsKnnSearch<F>>>,
) -> Result<Vec<F>, Error>
where
    S: PointSource<F> + ?Sized,
{
    // Unwrap the distance function or use the default
    let knn_search = knn_search.unwrap_or(Box::new(FlatKdTreeSearch::default()));

    if data.len() == 0 {
        return Err(Error::EmptyInput);
    }
    let dim = data.dim();

    // Borrow (or gather) every point once up front
    let points = (0..data.len())
        .map(|idx| data.point(idx))
        .collect::<Result<Vec<Cow<'_, [F]>>, Error>>()?;

    for (row, point) in points.iter().enumerate() {
        if point.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                found: point.len(),
                row,
            });
        }
    }

    // Let's prepare some Floats to work with
    let lambda_float = F::from(lambda).ok_or(Error::CastingError("lambda".to_string()))?;
    let two_squared = F::from(2.0).ok_or(Error::CastingError("2.0".to_string()))?;

    let (pdists, neighbor_indices_flat) = knn_search.pdists(dim, points, k, lambda)?;

    // Calculate the Probabilistic Outlier Factor for each point
    let plofs = match &neighbor_indices_flat {
        NeighborIndices::U32(indices) => calc_plofs(indices, &pdists, k),
        NeighborIndices::U64(indices) => calc_plofs(indices, &pdists, k),
    };

    // Aggregate the Probabilistic Outlier Factor (nPLOF)
    let nplof = calc_nplof(&plofs, lambda_float);

    // Calculate the local outlier probability
    let local_outlier_prob = plofs
        .iter()
        .map(|x| erf_approx(*x / (nplof * two_squared.sqrt())).max(F::zero()))
        .collect::<Vec<F>>();

    Ok(local_outlier_prob)
}

/// Probabilistic Outlier Factor (PLOF) for every point
///
/// # Arguments
/// * `neighbor_indices` - Indices of the k nearest neighbors of every point, `k` per point
/// * `pdists` - Probabilistic distance of every point
/// * `k` - Number of neighbors per point
///
fn calc_plofs<F, I>(neighbor_indices: &[I], pdists: &[F], k: usize) -> Vec<F>
where
    F: LoopFloat,
    I: KnnIndex,
{
    let plof_for = |(indices, pdist): (&[I], &F)| calc_plof(indices, *pdist, pdists);

    #[cfg(feature = "parallel")]
    return neighbor_indices
        .par_chunks(k)
        .zip(pdists.par_iter())
        .map(plof_for)
        .collect::<Vec<F>>();
    #[cfg(not(feature = "parallel"))]
    return neighbor_indices
        .chunks(k)
        .zip(pdists.iter())
        .map(plof_for)
        .collect::<Vec<F>>();
}

/// Probabilistic Outlier Factor (PLOF) for a point
///
/// # Arguments
/// * `neighbor_indices` - Indices of the point's k nearest neighbors
/// * `pdist` - Probabilistic distance of the point
/// * `pdists` - Probabilistic distance of the points
///
fn calc_plof<F, I>(neighbor_indices: &[I], pdist: F, pdists: &[F]) -> F
where
    F: LoopFloat,
    I: KnnIndex,
{
    let nn_mean = neighbor_indices
        .iter()
        .map(|idx| pdists[idx.to_usize()])
        .sum::<F>()
        / F::from(neighbor_indices.len()).unwrap();

    pdist / nn_mean - F::one()
}

/// Aggregate Probabilistic Outlier Factor (nPLOF)
///
/// # Arguments
/// * `plofs` - Array of PLOF values
///
fn calc_nplof<F>(plofs: &[F], lambda: F) -> F
where
    F: LoopFloat,
{
    let plofs_squared_mean =
        plofs.iter().map(|x| x.powi(2)).sum::<F>() / F::from(plofs.len()).unwrap();

    lambda * plofs_squared_mean.sqrt()
}

/// Approximate the error function (erf) according to
/// > Abramowitz, Milton, and Irene A. Stegun, eds.
/// > Handbook of mathematical functions with formulas, graphs, and mathematical tables. Vol. 55. US Government printing office, 1948.
/// > Equation 7.1.25
///
/// # Arguments
/// * `x` - Input value
///
fn erf_approx<F>(x: F) -> F
where
    F: LoopFloat,
{
    F::one()
        - F::one()
            / (F::one()
                + F::from(0.278393).unwrap() * x
                + F::from(0.230389).unwrap() * x.powi(2)
                + F::from(0.000972).unwrap() * x.powi(3)
                + F::from(0.078108).unwrap() * x.powi(4))
            .powi(4)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use ndarray::Array1;
    use ndarray_stats::DeviationExt;
    use polars::prelude::*;

    #[test]
    fn test_loop() {
        // Test file contains a peptide spectrum matches form a proteomics-MS experiment with a precalculated loop score (PyNomaly)
        // based on the features xcorr, ions_matched_ratio and mass_diff, using lambda=3 (default) and k=1000
        let df_file_path = PathBuf::from("test_files/scored_psms.tsv");

        // Read the TSV file into a DataFrame
        let df = CsvReadOptions::default()
            .with_has_header(true)
            .with_parse_options(CsvParseOptions::default().with_separator(b'\t'))
            .try_into_reader_with_file_path(Some(df_file_path))
            .unwrap()
            .finish()
            .unwrap();

        // Select the relevant columns
        let feature_df = df
            .select(["xcorr", "ions_matched_ratio", "mass_diff"])
            .unwrap();

        // Convert the DataFrame to a 2D array
        // The data is expected to be in contiguous memory therefore we use the C-order
        let array = feature_df.to_ndarray::<Float64Type>(IndexOrder::C).unwrap();

        // Convert the 2D array into nested Vecs, the input type expected by `local_outlier_probabilities`
        let points = array
            .outer_iter()
            .map(|row| row.to_vec())
            .collect::<Vec<Vec<f64>>>();

        // Calculate the local outlier probabilities
        let loop_score = local_outlier_probabilities(&points, 1000, 3, None).unwrap();

        assert_eq!(loop_score.len(), df.height());

        let loop_score_py = df
            .column("loop_score")
            .unwrap()
            .f64()
            .unwrap()
            .into_no_null_iter()
            .collect::<Array1<_>>();

        let rmse = Array1::from(loop_score)
            .root_mean_sq_err(&loop_score_py)
            .unwrap();

        // RMSE under 0.02 should be good enough
        assert!(rmse < 0.02, "RMSE > 0.02");
    }
}
