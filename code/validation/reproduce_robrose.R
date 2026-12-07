# Bridge to the authors' unmodified GPL robROSE source; not a reimplementation.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 5)
.libPaths(c("data/r_library", .libPaths()))
suppressPackageStartupMessages(library(MASS))
suppressPackageStartupMessages(library(robustbase))
source(args[2])
d <- read.csv(args[1], check.names = FALSE)
stopifnot(all(d$Class %in% c(0,1)), sum(d$Class == 1) > ncol(d))
res <- robROSE(Class ~ ., data = d, dup_size = 9L,
               alpha = 0.5, const = 1, seed = as.integer(args[4]))
write.csv(res$data, args[3], row.names = FALSE)
write.csv(data.frame(R = R.version.string,
                    robustbase = as.character(packageVersion("robustbase")),
                    MASS = as.character(packageVersion("MASS")),
                    original_minority = sum(d$Class == 1),
                    original_minority_outliers = length(res$ind.mino.out),
                    synthetic_rows = nrow(res$data)), args[5], row.names = FALSE)
