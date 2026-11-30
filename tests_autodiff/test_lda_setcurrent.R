# Copyright (C) 2026 AI4BayesCode.
# Licensed under the GNU General Public License v2.0 or later
# (GPL-2.0-or-later). See COPYING / LICENSE at the repo root.
# ============================================================================
# test_lda_setcurrent.R
#
# R-level functional test for LdaCollapsedGibbs.cpp's six-method contract,
# focused on set_current dispatcher behavior. Mirrors the style of
# tests_autodiff/test_bart_setcurrent.R per system_design.md §16
# pre-merge checklist.
#
# Coverage:
#  (T1) round-trip: get_current -> set_current does not crash; state
#       unchanged when the round-tripped z is plugged back in.
#  (T2) untouched-key preservation: passing only `z` does not affect the
#       DATA keys w / doc of get_current(TRUE) or the lengths of theta / phi.
#  (T3) unknown-key tolerance: `set_current(list(unknown_xyz = 42))`
#       does not error.
#  (T4) read-only keys: `set_current(list(theta = ...))` and
#       `set_current(list(phi = ...))` raise nothing, warn nothing and
#       change nothing.
#  (T5) dimension validation: `set_current(list(z = wrong_length))` errors.
#  (T6) range validation: `set_current(list(z = entries_out_of_range))`
#       errors.
#  (T7) w/doc single-side update: `set_current(list(w = ...))` and
#       `set_current(list(doc = ...))` at length N work at construction
#       (before first step) and hold after step(); another length errors.
#  (T8) multi-iteration stability: 100 outer iterations of (set_current,
#       step) with intermittent z resets do not crash; counts are
#       always consistent post-step.
# ============================================================================

script_dir <- local({
    cmdargs <- commandArgs(trailingOnly = FALSE)
    farg    <- grep("^--file=", cmdargs, value = TRUE)
    if (length(farg))
        dirname(normalizePath(sub("^--file=", "", farg[1])))
    else getwd()
})
AI4BayesCode_dir <- normalizePath(file.path(script_dir, ".."))
source(file.path(AI4BayesCode_dir, "R", "AI4BayesCode_helpers.R"))

ai4bayescode_source_checkout(
    file.path(AI4BayesCode_dir, "examples", "LdaCollapsedGibbs.cpp"),
    AI4BayesCode_path = AI4BayesCode_dir, verbose = FALSE)

cat("\n===== LdaCollapsedGibbs set_current contract tests =====\n")

# Build a small fixture corpus.
M <- 4L; V <- 6L; K <- 2L
N <- 24L
set.seed(7L)
w_full   <- as.integer(sample.int(V, N, replace = TRUE))
doc_full <- as.integer(sample.int(M, N, replace = TRUE))
build_block <- function(seed = 1L, keep_history = FALSE) {
    new(LdaCollapsedGibbs, w_full, doc_full, M, V, K,
        rep(1.0, K), rep(1.0, V), seed, keep_history)
}

results <- list()
record <- function(name, ok, info = NULL) {
    results[[name]] <<- list(pass = ok, info = info)
    cat(sprintf("  [%s] %s%s\n",
                if (ok) "PASS" else "FAIL",
                name,
                if (!is.null(info) && !ok) paste0(" -- ", info) else ""))
}

# --------------------------------------------------------------------------
# (T1) round-trip
# --------------------------------------------------------------------------
{
    m <- build_block(seed = 11L)
    m$step(50L)
    cur1 <- m$get_current()
    # set_current with the z just produced
    m$set_current(list(z = cur1$z))
    cur2 <- m$get_current()
    ok <- identical(cur1$z, cur2$z) &&
          isTRUE(all.equal(cur1$theta, cur2$theta)) &&
          isTRUE(all.equal(cur1$phi,   cur2$phi))
    record("T1 round-trip", ok)
}

# --------------------------------------------------------------------------
# (T2) untouched-key preservation
# --------------------------------------------------------------------------
{
    m <- build_block(seed = 22L)
    m$step(20L)
    cur_before <- m$get_current(TRUE)
    # Set only z; w, doc (DATA) and the lengths M*K, K*V should be unchanged.
    m$set_current(list(z = cur_before$z))
    cur_after <- m$get_current(TRUE)
    ok <- identical(as.numeric(cur_after$w),   as.numeric(w_full))   &&
          identical(as.numeric(cur_after$doc), as.numeric(doc_full)) &&
          length(cur_after$theta) == M * K &&
          length(cur_after$phi)   == K * V
    record("T2 untouched-key preservation", ok)
}

# --------------------------------------------------------------------------
# (T3) unknown-key tolerance
# --------------------------------------------------------------------------
{
    m <- build_block(seed = 33L)
    m$step(5L)
    err <- tryCatch({
        # Both values must be numeric: set_current takes a state_map
        # (map<string, arma::vec>), so a character value fails Rcpp's
        # conversion before set_current is ever entered -- that would test
        # the signature, not unknown-key tolerance.
        m$set_current(list(unknown_xyz = 42, foo = 3.14))
        NULL
    }, error = function(e) e)
    record("T3 unknown-key tolerance", is.null(err),
           info = if (!is.null(err)) conditionMessage(err))
}

# --------------------------------------------------------------------------
# (T4) read-only keys (theta + phi)
# --------------------------------------------------------------------------
{
    m <- build_block(seed = 44L)
    cur_before <- m$get_current()
    n_warn <- 0L
    count_warn <- function(w) {
        n_warn <<- n_warn + 1L
        invokeRestart("muffleWarning")
    }
    err_th <- tryCatch(withCallingHandlers({
        m$set_current(list(theta = matrix(0.5, M, K)))
        NULL
    }, warning = count_warn), error = function(e) e)
    err_ph <- tryCatch(withCallingHandlers({
        m$set_current(list(phi = matrix(1 / V, K, V)))
        NULL
    }, warning = count_warn), error = function(e) e)
    ok <- is.null(err_th) && is.null(err_ph) && n_warn == 0L &&
          identical(m$get_current(), cur_before)
    record("T4 read-only theta / phi", ok,
           info = if (!is.null(err_th)) conditionMessage(err_th)
                  else if (!is.null(err_ph)) conditionMessage(err_ph)
                  else sprintf("%d warning(s)", n_warn))
}

# --------------------------------------------------------------------------
# (T5) dimension validation: wrong-length z
# --------------------------------------------------------------------------
{
    m <- build_block(seed = 55L)
    err <- tryCatch({
        m$set_current(list(z = rep(1, N - 5)))  # too short
        NULL
    }, error = function(e) e)
    record("T5 wrong-length z rejection", !is.null(err),
           info = if (!is.null(err)) conditionMessage(err))
}

# --------------------------------------------------------------------------
# (T6) range validation: entries out of {1..K}
# --------------------------------------------------------------------------
{
    m <- build_block(seed = 66L)
    err <- tryCatch({
        m$set_current(list(z = c(rep(1, N - 1), K + 1)))
        NULL
    }, error = function(e) e)
    record("T6 z entries out of range rejection", !is.null(err),
           info = if (!is.null(err)) conditionMessage(err))
}

# --------------------------------------------------------------------------
# (T7) w/doc single-side update + wrong-length reject
# --------------------------------------------------------------------------
{
    m <- build_block(seed = 77L)
    # Single-side updates at length N are accepted (DATA, N fixed).
    w_new <- rev(w_full); doc_new <- rev(doc_full)
    err_w_only <- tryCatch({
        m$set_current(list(w = w_new))  # without doc
        NULL
    }, error = function(e) e)
    err_doc_only <- tryCatch({
        m$set_current(list(doc = doc_new))
        NULL
    }, error = function(e) e)
    holds <- function() {
        cur <- m$get_current(TRUE)
        identical(as.numeric(cur$w), as.numeric(w_new)) &&
            identical(as.numeric(cur$doc), as.numeric(doc_new))
    }
    held_at_set <- holds()
    m$step(1L)
    err_len <- tryCatch({
        m$set_current(list(w = w_new[-1]))  # length N - 1
        NULL
    }, error = function(e) e)
    ok <- is.null(err_w_only) && is.null(err_doc_only) && held_at_set &&
          holds() && !is.null(err_len)
    record("T7 single-side w/doc update", ok,
           info = if (!is.null(err_w_only)) conditionMessage(err_w_only)
                  else if (!is.null(err_doc_only)) conditionMessage(err_doc_only))
}

# --------------------------------------------------------------------------
# (T8) multi-iteration stability with intermittent z resets
# --------------------------------------------------------------------------
{
    m <- build_block(seed = 88L)
    crashed <- FALSE
    for (it in seq_len(100)) {
        # Periodic z reset to a random valid assignment.
        if (it %% 20 == 0) {
            new_z <- sample.int(K, N, replace = TRUE)
            tryCatch(m$set_current(list(z = new_z)),
                     error = function(e) { crashed <<- TRUE; NULL })
            if (crashed) break
        }
        tryCatch(m$step(1L),
                 error = function(e) { crashed <<- TRUE; NULL })
        if (crashed) break
    }
    cur <- m$get_current()
    # theta and phi cross the backend boundary FLAT and column-major -- a
    # state_map is map<string, arma::vec>, so the values carry no matrix shape
    # (LdaCollapsedGibbs.cpp, get_current). Reshape before summing:
    # theta is M x K (one row per document), phi is K x V (one row per topic).
    th <- matrix(cur$theta, M, K)
    ph <- matrix(cur$phi,   K, V)
    ok <- !crashed &&
          all(cur$z %in% seq_len(K)) &&
          all(abs(rowSums(th) - 1) < 1e-9) &&
          all(abs(rowSums(ph) - 1) < 1e-9)
    record("T8 multi-iteration stability", ok)
}

# ==========================================================================
n_pass <- sum(sapply(results, function(r) isTRUE(r$pass)))
n_total <- length(results)
cat(sprintf("\n===== summary: %d / %d PASS =====\n", n_pass, n_total))
if (n_pass < n_total) {
    cat("FAILURES:\n")
    for (nm in names(results)) {
        if (!isTRUE(results[[nm]]$pass)) {
            cat("  ", nm,
                if (!is.null(results[[nm]]$info))
                    paste0(" -- ", results[[nm]]$info)
                else "", "\n")
        }
    }
    quit(save = "no", status = 1L)
}
quit(save = "no", status = 0L)
