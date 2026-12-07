# An explicit numerical adaptation, not the authors' original implementation.
# No data perturbation, dimension removal, or covariance regularization.
mcd_valid <- function(result, n, p) {
  is.list(result) && length(result$mah) == n &&
    all(is.finite(result$mah)) && all(result$mah >= 0) &&
    length(result$center) == p && all(is.finite(result$center)) &&
    is.matrix(result$cov) && identical(dim(result$cov), c(p, p)) &&
    all(is.finite(result$cov)) &&
    isSymmetric(result$cov, tol = 1e-10) &&
    !inherits(try(chol(result$cov), silent = TRUE), "try-error")
}

make_mcd_adapter <- function(audit, estimator = robustbase::covMcd) {
  function(x, alpha = 0.5, nsamp = 500, ...) {
    n <- nrow(x); p <- ncol(x)
    had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    rng <- if (had_seed) get(".Random.seed", envir = .GlobalEnv) else NULL
    restore_rng <- function() {
      if (had_seed) assign(".Random.seed", rng, envir = .GlobalEnv)
      else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
        rm(".Random.seed", envir = .GlobalEnv)
    }
    audit$fast_warnings <- character()
    result <- tryCatch(withCallingHandlers(
      estimator(x, alpha = alpha, nsamp = nsamp, ...),
      warning = function(w) {
        audit$fast_warnings <- c(audit$fast_warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }), error = function(e) {
        audit$fast_error <- conditionMessage(e)
        NULL
      })
    audit$fallback_used <- !mcd_valid(result, n, p)
    if (audit$fallback_used) {
      audit$fast_singularity <- if (is.null(result$singularity$kind)) "invalid_or_error" else result$singularity$kind
      # Failed random search must not change subsequent synthetic-sampling RNG.
      restore_rng()
      result <- estimator(x, alpha = alpha, nsamp = "deterministic", ...)
      restore_rng()
      if (!mcd_valid(result, n, p))
        stop("Both Fast MCD and deterministic MCD returned invalid estimates; no samples generated")
    }
    audit$mcd_method <- result$method
    audit$mcd_h <- result$quan
    audit$cov_min_eigenvalue <- min(eigen(result$cov, symmetric = TRUE, only.values = TRUE)$values)
    audit$minority_n <- n
    audit$numeric_p <- p
    result
  }
}
