.libPaths(c("data/r_library", .libPaths()))
source("code/validation/robrose_mcd_adapter.R")
x <- matrix(seq_len(60), ncol = 3)
good <- list(mah = rep(1, nrow(x)), center = rep(0, 3), cov = diag(3),
             method = "test estimate", quan = 12)
stopifnot(mcd_valid(good, 20L, 3L))
stopifnot(!mcd_valid(NULL, 20L, 3L))
for (field in c("mah", "center", "cov")) {
  bad <- good; bad[[field]][1] <- NaN
  stopifnot(!mcd_valid(bad, 20L, 3L))
}
bad <- good; bad$cov[1,1] <- -1
stopifnot(!mcd_valid(bad, 20L, 3L))

# Valid author result and RNG behavior must pass through unchanged.
audit <- new.env()
pass <- make_mcd_adapter(audit, function(...) { runif(1); good })
set.seed(7); runif(1); expected_rng <- .Random.seed
set.seed(7); stopifnot(identical(pass(x), good),
                      !audit$fallback_used, identical(.Random.seed, expected_rng))

# Failed random search is audited and cannot advance synthetic-sampling RNG.
audit <- new.env(); calls <- list()
repair <- make_mcd_adapter(audit, function(x, alpha, nsamp, ...) {
  calls[[length(calls)+1]] <<- list(alpha = alpha, nsamp = nsamp)
  if (identical(nsamp, 500)) {
    runif(10); warning("singular test estimate")
    return(list(mah = NULL, singularity = list(kind = "on.hyperplane")))
  }
  good
})
set.seed(42); expected_rng <- .Random.seed
stopifnot(identical(repair(x), good), audit$fallback_used,
          identical(.Random.seed, expected_rng), length(calls) == 2,
          calls[[2]]$alpha == .5, calls[[2]]$nsamp == "deterministic",
          audit$fast_singularity == "on.hyperplane",
          audit$fast_warnings == "singular test estimate")

# A second invalid estimate must fail rather than fabricate distances/samples.
twice_bad <- make_mcd_adapter(new.env(), function(...) list(mah = NULL))
stopifnot(inherits(try(twice_bad(x), silent = TRUE), "try-error"))
cat("MCD adapter checks passed\n")

# When a source is supplied, a healthy real author function must be identical.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 1) {
  suppressPackageStartupMessages(library(MASS))
  suppressPackageStartupMessages(library(robustbase))
  source(args[1])
  set.seed(123)
  d <- data.frame(Class = c(rep(1L, 40), rep(0L, 60)),
                  A = rnorm(100), B = rnorm(100), C = rnorm(100))
  baseline <- robROSE(Class ~ ., d, dup_size = 9L, seed = 42)
  audit <- new.env()
  adapted <- robROSE
  scope <- new.env(parent = environment(adapted))
  scope$covMcd <- make_mcd_adapter(audit)
  environment(adapted) <- scope
  repaired <- adapted(Class ~ ., d, dup_size = 9L, seed = 42)
  stopifnot(!audit$fallback_used, identical(baseline$data, repaired$data),
            identical(baseline$mahdists, repaired$mahdists))
  cat("Healthy author function unchanged\n")
}
