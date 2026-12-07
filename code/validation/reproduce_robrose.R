# Bridge to the authors' unmodified GPL robROSE source; not a reimplementation.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% c(5, 6))
mode <- if (length(args) == 6) args[6] else "author"
stopifnot(mode %in% c("author", "deterministic-fallback"))
.libPaths(c("data/r_library", .libPaths()))
suppressPackageStartupMessages(library(MASS))
suppressPackageStartupMessages(library(robustbase))
source(args[2])
audit <- new.env(parent = emptyenv())
if (mode == "deterministic-fallback") {
  source("code/validation/robrose_mcd_adapter.R")
  # Scope the override to this function; leave package namespace/source intact.
  adapter_env <- new.env(parent = environment(robROSE))
  adapter_env$covMcd <- make_mcd_adapter(audit)
  environment(robROSE) <- adapter_env
}
d <- read.csv(args[1], check.names = FALSE)
stopifnot(all(d$Class %in% c(0,1)), sum(d$Class == 1) > ncol(d))
res <- robROSE(Class ~ ., data = d, dup_size = 9L,
               alpha = 0.5, const = 1, seed = as.integer(args[4]))
stopifnot(nrow(res$data) == 9L * sum(d$Class == 1),
          all(res$data$Class == 1), all(is.finite(as.matrix(res$data))))
write.csv(res$data, args[3], row.names = FALSE)
write.csv(data.frame(R = R.version.string,
                    robustbase = as.character(packageVersion("robustbase")),
                    MASS = as.character(packageVersion("MASS")),
                    original_minority = sum(d$Class == 1),
                    original_minority_outliers = length(res$ind.mino.out),
                    synthetic_rows = nrow(res$data), mcd_mode = mode,
                    fallback_used = isTRUE(audit$fallback_used),
                    mcd_method = if (is.null(audit$mcd_method)) "author_default" else audit$mcd_method,
                    mcd_h = if (is.null(audit$mcd_h)) NA else audit$mcd_h,
                    cov_min_eigenvalue = if (is.null(audit$cov_min_eigenvalue)) NA else audit$cov_min_eigenvalue,
                    fast_singularity = if (is.null(audit$fast_singularity)) "" else audit$fast_singularity,
                    fast_warnings = paste(audit$fast_warnings, collapse = " | "),
                    fast_error = if (is.null(audit$fast_error)) "" else audit$fast_error),
          args[5], row.names = FALSE)
