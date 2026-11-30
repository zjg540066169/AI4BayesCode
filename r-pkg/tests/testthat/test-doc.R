# ai4bayescode_doc() parses usage from .cpp source (no compilation needed).

test_that("ai4bayescode_doc parses a sampler class from a .cpp path", {
    cpp <- ai4bayescode_examples_path("GaussianLocationScale.cpp")
    skip_if(!nzchar(cpp), "bundled example not found")

    info <- ai4bayescode_doc(cpp)
    expect_equal(info$class, "GaussianLocationScale")
    nms <- vapply(info$constructor, function(a) a$name, "")
    expect_true(all(c("y", "rng_seed", "keep_history") %in% nms))
    # the optional arg carries its default
    kh <- Filter(function(a) a$name == "keep_history", info$constructor)[[1]]
    expect_false(is.na(kh$default))
})

test_that("ai4bayescode_doc handles a [[Rcpp::export]] function file", {
    # Bundled examples are now class/module files (frontend-independent refactor),
    # so use a synthetic function-style fixture to exercise the export-parsing path.
    cpp <- tempfile(fileext = ".cpp")
    writeLines(c(
        "#include <Rcpp.h>",
        "// [[Rcpp::export]]",
        "Rcpp::NumericVector spike_slab_sinh_chain(int n, double a = 1.0) {",
        "    return Rcpp::NumericVector(n);",
        "}"), cpp)
    on.exit(unlink(cpp))

    info <- ai4bayescode_doc(cpp)
    expect_true(is.na(info$class))                                   # no RCPP_MODULE class
    expect_true("spike_slab_sinh_chain" %in% names(info$exports))    # the exported fn
})

test_that("ai4bayescode_doc surfaces @example:R and falls back when absent", {
    f <- tempfile(fileext = ".cpp")
    writeLines(c(
        "// ============================================================",
        "//  Fix.cpp -- toy model",
        "//  y ~ Normal(mu, sigma).",
        "// @example:R",
        "//   library(AI4BayesCode)",
        "//   y <- rnorm(50)",
        "//   m <- new(Fix, y, 1L)",
        "//   m$step(100)",
        "// @example:python",
        "//   import numpy as np, AI4BayesCode",
        "//   m = mod.Fix(np.random.randn(50), 1)",
        "// @example:end",
        "// ============================================================",
        "// [[Rcpp::depends(RcppArmadillo)]]",
        "#include <RcppArmadillo.h>",
        "class Fix { public: Fix(const arma::vec& y, int rng_seed){} void step(int n){} };",
        "RCPP_MODULE(Fix_module){ Rcpp::class_<Fix>(\"Fix\").constructor<arma::vec,int>().method(\"step\", &Fix::step); }"
    ), f)
    info <- ai4bayescode_doc(f)
    # the R block is surfaced; the python block does NOT leak into the R card
    expect_true(any(grepl("rnorm", info$example)))
    expect_false(any(grepl("np.random", info$example)))
    # the @example block is NOT swallowed into the model description
    expect_false(any(grepl("@example|rnorm", info$description)))
    # internal parser also extracts the python block on demand
    src <- paste(readLines(f), collapse = "\n")
    expect_true(any(grepl("np.random", AI4BayesCode:::.ai4b_parse_example(src, "python"))))

    # a file with no @example block -> example is NULL (auto-stub fallback)
    g <- tempfile(fileext = ".cpp")
    writeLines(c(
        "//  G.cpp -- m",
        "// [[Rcpp::depends(RcppArmadillo)]]",
        "#include <RcppArmadillo.h>",
        "class G { public: G(const arma::vec& y){} void step(int n){} };",
        "RCPP_MODULE(G_module){ Rcpp::class_<G>(\"G\").constructor<arma::vec>().method(\"step\", &G::step); }"
    ), g)
    expect_null(ai4bayescode_doc(g)$example)
})

test_that("every bundled example renders a usable doc card", {
    files <- list.files(ai4bayescode_examples_path(), pattern = "\\.cpp$",
                        full.names = TRUE)
    skip_if(length(files) == 0L, "no bundled examples")
    bad <- character(0)
    for (f in files) {
        info <- tryCatch({ utils::capture.output(r <- ai4bayescode_doc(f)); r },
                         error = function(e) e)
        ok <- !inherits(info, "error") &&
            (length(info$constructor) > 0 || length(info$exports) > 0)
        if (!ok) bad <- c(bad, basename(f))
    }
    expect_equal(bad, character(0))
})

test_that("the Methods list covers clear_history and the macro-bound methods", {
    card_methods <- function(f) {
        out <- utils::capture.output(invisible(ai4bayescode_doc(f)))
        i <- which(out == "Methods:"); j <- which(out == "Example:")
        out[(i + 1L):(if (length(j)) j[1L] - 1L else length(out))]
    }
    has <- function(lines, nm) any(startsWith(lines, paste0("  $", nm, "(")))

    # AI4BAYESCODE_BIND_KERNEL_CONTROL / AI4BAYESCODE_BIND_READAPT_NUTS register
    # their methods although no .method("...") names them in the source; a
    # macro name in a comment registers nothing.
    src <- c(
        "//  M.cpp -- m",
        "// [[Rcpp::depends(RcppArmadillo)]]",
        "#include <RcppArmadillo.h>",
        "class M {",
        "public:",
        "    M(const arma::vec& y) {}",
        "    void step(int n) {}",
        "};",
        "RCPP_MODULE(M_module){ Rcpp::class_<M>(\"M\").constructor<arma::vec>()",
        "    .method(\"step\", &M::step)",
        "    .method(\"get_history\", &M::get_history)",
        "    AI4BAYESCODE_BIND_READAPT_NUTS(M)",
        "    AI4BAYESCODE_BIND_KERNEL_CONTROL(M); }")
    f <- tempfile(fileext = ".cpp"); on.exit(unlink(f), add = TRUE)
    writeLines(src, f)
    m <- card_methods(f)
    for (nm in c("clear_history", "freeze", "unfreeze", "get_frozen", "readapt_NUTS"))
        expect_true(has(m, nm), info = nm)
    expect_false(any(grepl("warmup included", m, fixed = TRUE)))

    g <- tempfile(fileext = ".cpp"); on.exit(unlink(g), add = TRUE)
    writeLines(c(src[1:10], "    // AI4BAYESCODE_BIND_KERNEL_CONTROL(M)", "    ; }"), g)
    m <- card_methods(g)
    for (nm in c("clear_history", "freeze", "unfreeze", "get_frozen", "readapt_NUTS"))
        expect_false(has(m, nm), info = nm)

    # Every bundled example lists clear_history().
    files <- list.files(ai4bayescode_examples_path(), pattern = "\\.cpp$",
                        full.names = TRUE)
    skip_if(length(files) == 0L, "no bundled examples")
    without <- basename(files)[!vapply(files, function(x)
        has(card_methods(x), "clear_history"), logical(1))]
    expect_equal(without, character(0))
})

test_that("a source bound with AI4BAYESCODE_BIND_GET_CURRENT lists get_current", {
    card_methods <- function(f) {
        out <- utils::capture.output(invisible(ai4bayescode_doc(f)))
        i <- which(out == "Methods:"); j <- which(out == "Example:")
        out[(i + 1L):(if (length(j)) j[1L] - 1L else length(out))]
    }
    src <- c(
        "//  K.cpp -- m",
        "// [[Rcpp::depends(RcppArmadillo)]]",
        "#include <RcppArmadillo.h>",
        "class K {",
        "public:",
        "    K(const arma::vec& y) {}",
        "    void step(int n) {}",
        "};",
        "RCPP_MODULE(K_module){ Rcpp::class_<K>(\"K\").constructor<arma::vec>()",
        "    .method(\"step\", &K::step)",
        "    AI4BAYESCODE_BIND_GET_CURRENT(K)",
        "    AI4BAYESCODE_BIND_KERNEL_CONTROL(K); }")
    f <- tempfile(fileext = ".cpp"); on.exit(unlink(f), add = TRUE)
    writeLines(src, f)
    m <- card_methods(f)
    expect_true(any(startsWith(m, "  $get_current(")))
    expect_true(any(grepl("get_current(TRUE)", m, fixed = TRUE)))   # canonical line

    # The macro name in a comment registers nothing.
    g <- tempfile(fileext = ".cpp"); on.exit(unlink(g), add = TRUE)
    writeLines(sub("    AI4BAYESCODE_BIND_GET_CURRENT", "    // AI4BAYESCODE_BIND_GET_CURRENT",
                   src, fixed = TRUE), g)
    expect_false(any(startsWith(card_methods(g), "  $get_current(")))
})
