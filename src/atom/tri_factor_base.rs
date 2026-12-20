use std::error::Error;
use std::time::{Duration, Instant};

use ndarray::{Array2, Axis};
use ndarray_rand::rand::rngs::StdRng;
use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand_distr::Uniform;
use ndarray_rand::RandomExt;
use rayon::prelude::*;

use crate::submatrix::Submatrix;

/// Configuration shared by all tri-factorization methods
#[derive(Debug, Clone)]
pub struct TriFactorConfig {
    pub n_row_clusters: usize,
    pub n_col_clusters: usize,
    /// Outer convergence iterations (normalize + check after each).
    pub max_iter: usize,
    /// MUR update steps per outer iteration (before normalization).
    /// Old code used max_iter here (giving max_iter² total), causing O(10,000) updates.
    /// Default: 10, giving max_iter*10 total steps.
    pub inner_iter: usize,
    pub n_init: usize,
    pub tol: f64,
    pub seed: Option<u64>,
    /// Non-positive, non-finite or out-of-range durations disable the timeout.
    pub timeout_secs: Option<f64>,
}

impl Default for TriFactorConfig {
    fn default() -> Self {
        Self {
            n_row_clusters: 2,
            n_col_clusters: 2,
            max_iter: 100,
            inner_iter: 10,
            n_init: 1,
            tol: 1e-9,
            seed: None,
            timeout_secs: None,
        }
    }
}

/// Result from tri-factorization: X ≈ F * S * G^T
pub struct TriFactorResult {
    pub f: Array2<f64>,
    pub s: Array2<f64>,
    pub g: Array2<f64>,
    pub row_labels: Vec<usize>,
    pub col_labels: Vec<usize>,
}

/// Trait for algorithm-specific update rules in tri-factorization
pub trait TriFactorUpdater: Send + Sync {
    fn update_f(&self, x: &Array2<f64>, f: &mut Array2<f64>, s: &Array2<f64>, g: &Array2<f64>);
    fn update_g(&self, x: &Array2<f64>, f: &Array2<f64>, s: &Array2<f64>, g: &mut Array2<f64>);
    fn update_s(&self, x: &Array2<f64>, f: &Array2<f64>, s: &mut Array2<f64>, g: &Array2<f64>);
    fn compute_criterion(
        &self,
        x: &Array2<f64>,
        f: &Array2<f64>,
        s: &Array2<f64>,
        g: &Array2<f64>,
    ) -> f64;
    fn normalize(
        &self,
        x: &Array2<f64>,
        f: &mut Array2<f64>,
        s: &mut Array2<f64>,
        g: &mut Array2<f64>,
    );
}

/// Run tri-factorization with n_init random restarts.
/// Keeps the result with the best (lowest) criterion value.
///
/// Two-level loop structure:
/// - Outer loop: up to max_iter rounds, normalize + check convergence after each
/// - Inner loop: inner_iter MUR update steps (F, G, S) without normalization
pub fn run_tri_factorization(
    config: &TriFactorConfig,
    updater: &dyn TriFactorUpdater,
    x: &Array2<f64>,
) -> TriFactorResult {
    let n = x.nrows();
    let m = x.ncols();
    let k = config.n_row_clusters;
    let l = config.n_col_clusters;

    let mut best_criterion = f64::INFINITY;
    let mut best_f = Array2::zeros((n, k));
    let mut best_s = Array2::zeros((k, l));
    let mut best_g = Array2::zeros((m, l));

    let base_seed = config.seed.unwrap_or(42);
    let timeout = config
        .timeout_secs
        .filter(|&s| s > 0.0)
        .and_then(|s| Duration::try_from_secs_f64(s).ok());
    let start = Instant::now();
    let expired = || timeout.is_some_and(|limit| start.elapsed() >= limit);

    'restarts: for init_idx in 0..config.n_init {
        if expired() {
            break;
        }
        let seed = base_seed.wrapping_add(init_idx as u64);
        let mut rng = StdRng::seed_from_u64(seed);

        let mut f = Array2::random_using((n, k), Uniform::new(0.0, 1.0), &mut rng);
        let mut s = Array2::random_using((k, l), Uniform::new(0.0, 1.0), &mut rng);
        let mut g = Array2::random_using((m, l), Uniform::new(0.0, 1.0), &mut rng);

        let mut last_criterion: Option<f64> = None;

        for _outer in 0..config.max_iter {
            // Inner MUR updates (no normalization)
            for _inner in 0..config.inner_iter {
                if expired() {
                    break 'restarts;
                }
                updater.update_f(x, &mut f, &s, &g);
                updater.update_g(x, &f, &s, &mut g);
                updater.update_s(x, &f, &mut s, &g);
            }

            // Normalize and check convergence
            updater.normalize(x, &mut f, &mut s, &mut g);
            if expired() {
                break 'restarts;
            }
            let criterion = updater.compute_criterion(x, &f, &s, &g);
            let previous = last_criterion.replace(criterion);
            if previous.is_some_and(|value| (criterion - value).abs() <= config.tol) {
                break;
            }
        }

        // A final update or the criterion itself can consume the remaining time.
        if expired() {
            break;
        }
        let final_criterion =
            last_criterion.unwrap_or_else(|| updater.compute_criterion(x, &f, &s, &g));
        if !expired() && final_criterion < best_criterion {
            best_criterion = final_criterion;
            best_f = f;
            best_s = s;
            best_g = g;
        }
    }

    let row_labels = argmax_axis1(&best_f);
    let col_labels = argmax_axis1(&best_g);

    TriFactorResult {
        f: best_f,
        s: best_s,
        g: best_g,
        row_labels,
        col_labels,
    }
}

/// Compute argmax along axis 1 for each row (parallel for large matrices)
fn argmax_axis1(a: &Array2<f64>) -> Vec<usize> {
    let n_rows = a.nrows();

    if n_rows > 1000 {
        // Parallel for large matrices
        (0..n_rows)
            .into_par_iter()
            .map(|i| {
                let row = a.row(i);
                row.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            })
            .collect()
    } else {
        // Sequential for small matrices
        a.axis_iter(Axis(0))
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            })
            .collect()
    }
}

/// Build Submatrix instances from row/col cluster labels
/// Optimized: precompute cluster membership, parallel for many clusters
pub fn build_submatrices_from_labels<'a>(
    matrix: &'a Array2<f64>,
    row_labels: &[usize],
    col_labels: &[usize],
    n_row_clusters: usize,
    n_col_clusters: usize,
) -> Vec<Submatrix<'a, f64>> {
    // Precompute cluster membership (O(n) instead of O(n*k) per cluster)
    let mut row_clusters: Vec<Vec<usize>> = vec![Vec::new(); n_row_clusters];
    let mut col_clusters: Vec<Vec<usize>> = vec![Vec::new(); n_col_clusters];

    for (idx, &label) in row_labels.iter().enumerate() {
        if label < n_row_clusters {
            row_clusters[label].push(idx);
        }
    }
    for (idx, &label) in col_labels.iter().enumerate() {
        if label < n_col_clusters {
            col_clusters[label].push(idx);
        }
    }

    // Build submatrices (parallel if many clusters)
    let n_total = n_row_clusters * n_col_clusters;

    if n_total > 16 {
        // Parallel for many clusters
        (0..n_row_clusters)
            .into_par_iter()
            .flat_map(|rc| {
                (0..n_col_clusters)
                    .filter_map(|cc| {
                        let rows = &row_clusters[rc];
                        let cols = &col_clusters[cc];
                        if rows.is_empty() || cols.is_empty() {
                            None
                        } else {
                            Submatrix::from_indices(matrix, rows, cols)
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    } else {
        // Sequential for few clusters
        let mut submatrices = Vec::with_capacity(n_total);
        for rc in 0..n_row_clusters {
            for cc in 0..n_col_clusters {
                let rows = &row_clusters[rc];
                let cols = &col_clusters[cc];
                if rows.is_empty() || cols.is_empty() {
                    continue;
                }
                if let Some(sub) = Submatrix::from_indices(matrix, rows, cols) {
                    submatrices.push(sub);
                }
            }
        }
        submatrices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::nbvd::NbvdUpdater;

    #[test]
    fn an_expired_last_update_cannot_replace_a_completed_restart() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        type A = Array2<f64>;
        struct Updater(AtomicUsize);
        impl TriFactorUpdater for Updater {
            fn update_f(&self, _: &A, _: &mut A, _: &A, _: &A) {}
            fn update_g(&self, _: &A, _: &A, _: &A, _: &mut A) {}
            fn update_s(&self, _: &A, _: &A, _: &mut A, _: &A) {}
            fn normalize(&self, _: &A, f: &mut A, _: &mut A, _: &mut A) {
                let restart = self.0.fetch_add(1, Ordering::Relaxed);
                if restart == 1 {
                    std::thread::sleep(Duration::from_millis(60));
                }
                f.fill((restart + 1) as f64);
            }
            fn compute_criterion(&self, _: &A, f: &A, _: &A, _: &A) -> f64 {
                2.0 - f[[0, 0]]
            }
        }

        let config = TriFactorConfig {
            max_iter: 1,
            inner_iter: 1,
            n_init: 2,
            timeout_secs: Some(0.04),
            ..Default::default()
        };
        let result = run_tri_factorization(&config, &Updater(AtomicUsize::new(0)), &A::eye(2));
        assert_eq!(result.f[[0, 0]], 1.0);
    }

    #[test]
    fn invalid_or_out_of_range_timeouts_are_disabled() {
        let x = Array2::eye(3);
        let mut config = TriFactorConfig {
            max_iter: 1,
            inner_iter: 1,
            ..Default::default()
        };
        let expected = run_tri_factorization(&config, &NbvdUpdater, &x);
        for seconds in [-1., 0., f64::NAN, f64::INFINITY, f64::MAX] {
            config.timeout_secs = Some(seconds);
            let result = run_tri_factorization(&config, &NbvdUpdater, &x);
            assert_eq!(result.f, expected.f);
        }
    }
}
