/// Keep all features together for sparse TF-IDF data. Target at most 512 MiB
/// per dense partition and four concurrent workers, before solver workspace.
pub fn row_partition_settings(rows: usize, cols: usize) -> (usize, usize, usize) {
    const BLOCK_BYTES: usize = 512 * 1024 * 1024;
    let rows_per_block = (BLOCK_BYTES / size_of::<f64>() / cols.max(1)).max(1);
    // The partitioner drops groups smaller than ten rows.
    let max_blocks = (rows / 10).max(2);
    let row_blocks = rows.div_ceil(rows_per_block).max(8).min(max_blocks);
    (row_blocks, 1, num_cpus::get().min(4))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_rcv1_blocks_fit_the_budget_without_splitting_features() {
        let (rows, cols) = (50_000, 47_236);
        let (m, n, threads) = row_partition_settings(rows, cols);
        assert_eq!(n, 1);
        let bytes = rows.div_ceil(m) * cols * size_of::<f64>();
        assert!(bytes <= 512 * 1024 * 1024);
        assert!(bytes * threads <= 2 * 1024 * 1024 * 1024);
        assert!(rows / m >= 10);
    }
}
