use std::borrow::Cow;

use crate::error::Error;

/// A source of points that can be queried by index, without requiring the caller
/// to convert their data into a specific owned container first.
///
/// A blanket implementation is provided for `[R] where R: AsRef<[T]>` (covers
/// `Vec<Vec<T>>`, `&[[T; M]]`, etc.), which borrows every point at zero cost.
/// To feed in a type from another crate (e.g. `ndarray::Array2<T>`) without adding
/// that crate as a dependency here, implement this trait for a thin wrapper around
/// it in your own code, e.g.:
///
/// ```ignore
/// struct NdarrayPoints<'a, T>(&'a ndarray::Array2<T>);
///
/// impl<'a, T: Clone> PointSource<T> for NdarrayPoints<'a, T> {
///     fn len(&self) -> usize {
///         self.0.nrows()
///     }
///     fn dim(&self) -> usize {
///         self.0.ncols()
///     }
///     fn point(&self, idx: usize) -> Result<std::borrow::Cow<'_, [T]>, Error> {
///         // `Array2::row` is a zero-copy view; `to_slice` only fails for non-contiguous arrays.
///         let row = self.0.row(idx);
///         Ok(std::borrow::Cow::Borrowed(row.to_slice().expect("contiguous row")))
///     }
/// }
/// ```
#[allow(clippy::len_without_is_empty)]
pub trait PointSource<T: Clone> {
    /// Number of points.
    fn len(&self) -> usize;
    /// Number of dimensions every point is expected to have.
    fn dim(&self) -> usize;
    /// Borrow (or, if the underlying storage isn't row-major, gather) the point at `idx`.
    fn point(&self, idx: usize) -> Result<Cow<'_, [T]>, Error>;
}

impl<T: Clone, R> PointSource<T> for [R]
where
    R: AsRef<[T]>,
{
    fn len(&self) -> usize {
        <[R]>::len(self)
    }

    fn dim(&self) -> usize {
        self.first().map(|row| row.as_ref().len()).unwrap_or(0)
    }

    fn point(&self, idx: usize) -> Result<Cow<'_, [T]>, Error> {
        Ok(Cow::Borrowed(self[idx].as_ref()))
    }
}

impl<T: Clone, R> PointSource<T> for Vec<R>
where
    R: AsRef<[T]>,
{
    fn len(&self) -> usize {
        PointSource::<T>::len(self.as_slice())
    }

    fn dim(&self) -> usize {
        PointSource::<T>::dim(self.as_slice())
    }

    fn point(&self, idx: usize) -> Result<Cow<'_, [T]>, Error> {
        PointSource::<T>::point(self.as_slice(), idx)
    }
}
