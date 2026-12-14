# generate.R
#
# NL -> validated sampler code, front doors:
#   ai4bayescode_generate(model_description, ...)  -- drive an LLM (Claude today) to
#                                                 generate a sampler, console-
#                                                 interactive for missing params
#                                                 and for PRIOR elicitation.
#   ai4bayescode_models()                          -- supported LLM registry.
#
# Design (2026-06-21):
#   * LLM-AGNOSTIC by design: the AI4BayesCode skill corpus works with any LLM.
#     `LLM` resolves through ai4bayescode_models() to a (provider, model id). The
#     Anthropic (Claude) provider is fully implemented as the illustration; other
#     providers are a clean extension point (an informative error until added).
#   * Model ids are bare Messages-API ids (e.g. `claude-opus-4-8`).
#   * `effort` is a SEPARATE knob (default "high") -- low effort yields low-quality
#     samplers, so quality-sensitive codegen defaults high.
#   * Interactive-if-missing: with interactive = TRUE, any NULL/empty parameter is
#     asked in the console (readline / menu). PRIORS are always elicited
#     interactively, by the model via an `ask_user` tool, one parameter at a time.
#   * Validation is MANDATORY and runs a validate -> repair-to-convergence loop:
#     each generation attempt is compiled (ai4bayescode_source) and its emitted
#     runner is executed; the runner MUST print `AI4BAYES_VALIDATE: PASS` as its
#     final line (max rank-normalized R-hat < 1.05 across two chains). On any
#     failure the compile / run output is fed back to the model for repair, up to
#     `max_attempts` times. After a PASS, one further turn requests the usage
#     example (example_<Class>.R / .py).

# ---------------------------------------------------------------------------
# Skill corpus helpers
# ---------------------------------------------------------------------------
#' @keywords internal
#' @noRd
.ai4b_skill <- function(name) {
    p <- ai4bayescode_skills_path(name)
    if (!nzchar(p) || !file.exists(p)) return("")
    paste(readLines(p, warn = FALSE), collapse = "\n")
}

#' @keywords internal
#' @noRd
.ai4b_default_skill_set <- function(backend) {
    base <- c("start.md", "codegen.md", "codegen_cpp.md", "block_catalogue/index.md",
              "constraints.md", "codegen_priors.md", "rcpp_api.md", "validator.md")
    runner <- switch(backend,
                     "R"      = "codegen_r_runner.md",
                     "Python" = "codegen_python_runner.md",
                     "both"   = c("codegen_r_runner.md", "codegen_python_runner.md"))
    unique(c(base, runner))
}

#' @keywords internal
#' @noRd
.ai4b_derive_class_name <- function(description) {
    d <- description %||% ""
    # A filesystem path (a slash, no spaces) is NOT a model description -- deriving
    # from its components yields garbage like "UsersJz3138Documents".
    if (grepl("[/\\\\]", d) && !grepl("\\s", trimws(d))) return("GeneratedModel")
    # Use only the PROSE before the first formula delimiter (`:` `~` `=` `(`), so a
    # model like "linear regression: y ~ N(Xb, s2)" -> "LinearRegression", not
    # "...RegressionBeta". Drop filler words so "I need a ..." -> the real name.
    d0 <- sub("[:~=(].*$", "", d)
    filler <- c("need","needs","want","wants","would","like","please","fit","fits","fitting",
                "sample","sampler","model","models","the","this","that","using","use","with",
                "for","data","have","has","give","make","build","create","code","generate",
                "implement","and","from","our","your","some","just")
    words <- regmatches(d0, gregexpr("[A-Za-z][A-Za-z0-9]*", d0))[[1]]
    words <- words[nchar(words) >= 3L & !tolower(words) %in% filler]
    words <- head(words, 3L)
    if (!length(words)) return("GeneratedModel")
    nm <- paste(paste0(toupper(substring(words, 1L, 1L)), substring(words, 2L)), collapse = "")
    if (!grepl("^[A-Za-z_]", nm)) nm <- paste0("M_", nm)
    substr(nm, 1L, 60L)
}

# Prior policy block. "interactive" -> instruct the model to elicit via ask_user.
#' @keywords internal
#' @noRd
.ai4b_prior_block <- function(priors) {
    if (identical(priors, "interactive")) {
        return(paste0(
"  - Priors: FIRST use every prior the model description ALREADY specifies\n",
"    -- e.g. `p(beta) propto 1`, `p(sigma) propto 1/sigma`, `beta ~ N(0, 10)`,\n",
"    `sigma ~ Half-Normal(2.5)` -- EXACTLY, and do NOT ask about them (a written\n",
"    prior IS the user's decision). ELICIT (via the `ask_user` tool, ONE\n",
"    parameter at a time: non-informative (default) / weakly-informative /\n",
"    literature-informed / fixed value / custom) ONLY the priors that are\n",
"    MISSING or genuinely AMBIGUOUS (e.g. Gamma(2,3) rate-vs-scale). If the\n",
"    description already specifies EVERY parameter's prior, ask NOTHING and go\n",
"    straight to code (codegen.md \u00a72: 'Spec already COMPLETE -> skip the entire\n",
"    elicitation'). (See codegen_priors.md.)"))
    }
    if (is.list(priors)) {
        lines <- vapply(seq_along(priors),
                        function(i) sprintf("    - %s: %s", names(priors)[i], priors[[i]]), "")
        return(paste0(
            "  - Priors: use these EXACTLY where given; for any parameter not listed,\n",
            "    use a strictly NON-INFORMATIVE prior (see table below).\n",
            paste(lines, collapse = "\n")))
    }
    if (identical(priors, "weakly")) {
        return("  - Priors: weakly-informative defaults are acceptable where the model\n    description does not specify a prior.")
    }
    paste0(
"  - Priors: where the model description specifies a prior, use it EXACTLY; for any\n",
"    parameter whose prior is NOT specified, use a strictly NON-INFORMATIVE prior\n",
"    (per-support defaults -- flat improper on real coefs, Jeffreys 1/sigma on\n",
"    positive scales, Beta(1,1) / Dirichlet(1..1) / LKJ(1) on probability / simplex /\n",
"    correlation, Jeffreys on count-rate & concentration -- with the full rationale\n",
"    in codegen_priors.md). Apply them SILENTLY; do not stop to ask.")
}

# Case-insensitive backend: a user may write "python"/"r"/"BOTH"; map to the
# canonical "R"/"Python"/"both" before match.arg. The default (an unmatched
# multi-value vector) passes through untouched.
#' @keywords internal
#' @noRd
.ai4b_norm_backend <- function(backend) {
    if (length(backend) != 1L) return(backend)
    nb <- unname(c(r = "R", python = "Python", both = "both")[tolower(trimws(backend))])
    if (is.na(nb)) backend else nb
}

#' @keywords internal
#' @noRd
.ai4b_build_user <- function(description, backend, output_path, classname,
                             priors, max_attempts, confirm_model = FALSE,
                             classname_fixed = FALSE) {
    # A class name set by the user is used as is; a derived one may be replaced.
    class_line <- if (isTRUE(classname_fixed)) sprintf(paste0(
"  - Class name:      %s (set by the user; valid C++ identifier). Use EXACTLY this\n",
"    name -- do NOT rename it -- in the class declaration, the module(s)\n",
"    (RCPP_MODULE / PYBIND11_MODULE), and the `// path:` file names.\n"),
        classname)
    else sprintf(paste0(
"  - Class name:      %s (valid C++ identifier). Use this name; but if it is generic\n",
"    (e.g. GeneratedModel) or does not describe the model, REPLACE it with a short,\n",
"    descriptive PascalCase name (e.g. BayesianLinearRegression, PoissonGLMM). Use the\n",
"    SAME name in the class declaration, the RCPP_MODULE, and the `// path:` file names.\n"),
        classname)
    confirm_block <- if (isTRUE(confirm_model)) paste0(
"  - Interactive: DO run start.md's pre-generation MODEL CONFIRMATION (codegen.md \u00a73)\n",
"    before writing any code -- but do NOT render a DAG (the user does not want one);\n",
"    keep the display-math model + the parameter summary table.\n")
    else paste0(
"  - Non-interactive: SKIP the model-confirmation pause; do NOT render a DAG. After any\n",
"    prior resolution, emit the COMPLETE files immediately.\n")
    paste0(
"You are deploying the AI4BayesCode library to GENERATE A SAMPLER for the model\n",
"described at the end of this message.\n\n",
"FOLLOW start.md (in the system prompt) EXACTLY -- including its FULL interactive\n",
"design flow. Pop EVERY design question start.md and the codegen skills specify, via\n",
"the `ask_user` tool -- including (not limited to): prior elicitation, sampler /\n",
"block preference (start.md upfront batch / codegen.md \u00a71.6), MCMC vs VI\n",
"(codegen.md \u00a76), the runtime-validation-harness deliverable choice (codegen.md\n",
"'Delivered-code validation harness'), the pre-generation model confirmation, any\n",
"methodology fork, and the R-hat gray-zone question. Do NOT decide any of them\n",
"silently and do NOT skip the design batch. The ONLY items ALREADY decided are the\n",
"runtime/harness settings below (the user set them on the function call) -- do NOT\n",
"re-ask THOSE.\n\n",
"TOOLS -- you have `read_file`, `grep`, and `glob` over the INSTALLED AI4BayesCode\n",
"package (examples/, skills/, include/). READ the relevant reference example with\n",
"`read_file` BEFORE writing the .cpp (its class shape, set_current, predict_at,\n",
"get_current, block config are all there); `grep` the headers/examples rather than\n",
"inventing an API; load on-demand skills (system_design.md, joint_nuts_failure.md,\n",
"hierarchical_re.md, label_switching.md) when the model calls for them.\n\n",
"ALREADY DECIDED (runtime/harness config -- do NOT re-ask these):\n",
sprintf("  - Runtime backend: %s\n", backend),
sprintf("  - Output folder:   %s/\n", output_path),
class_line,
sprintf("  - Up to %d total generate->validate attempts; iterate on failures.\n", max_attempts),
.ai4b_prior_block(priors), "\n",
confirm_block,
"\nDeliverables (emit as fenced code blocks labelled `// path: <out>/<file>`):\n",
sprintf("  - %s/%s.cpp                  (the sampler)\n", output_path, classname),
if (backend %in% c("R","both"))
  sprintf("  - %s/run_%s.R                (R runner / Layer-3 validation harness)\n", output_path, classname) else "",
if (backend %in% c("Python","both"))
  sprintf("  - %s/run_%s.py               (Python runner / Layer-3 validation harness)\n", output_path, classname) else "",
if (identical(backend, "both"))
  paste0("  - backend=both -> the ONE .cpp above must contain BOTH an RCPP_MODULE\n",
         "    AND a PYBIND11_MODULE, each under its `#ifdef AI4BAYESCODE_RCPP_MODULE`\n",
         "    / `#ifdef AI4BAYESCODE_PYBIND_MODULE` guard, so the single file compiles\n",
         "    from R AND Python (dual-module -- see codegen_cpp.md / examples/ODE_SIR.cpp).\n") else "",
"  - Register a y_rep stochastic refresher for the observation likelihood\n",
"    (MANDATORY -- Layer-3 R3 Bayesian p-values need posterior-predictive draws).\n",
"  - Code comments in English only.\n",
"  (Compile-pitfall + full API details are in codegen_cpp.md + the reference\n",
"   examples; READ them, do not guess.)\n",
"\nVALIDATION PROTOCOL (how the generator detects success -- keep this EXACT):\n",
"  - You MUST emit a validation runner (the run_* file above) whose FULL structure\n",
"    is in codegen_r_runner.md / codegen_python_runner.md (FOLLOW it): simulate data at\n",
"    known values; run TWO over-dispersed chains, each with the run_chain body that\n",
"    skill prescribes for the composite; rank-normalized R-hat across the chains. Its\n",
"    VERY LAST printed line MUST be EXACTLY one of:\n",
"           AI4BAYES_VALIDATE: PASS                    (max rank-R-hat < 1.05)\n",
"           AI4BAYES_VALIDATE: FAIL maxRhat=<value>    (otherwise)\n",
"  - The generator runs this runner and greps stdout for `AI4BAYES_VALIDATE: PASS`; on\n",
"    ANY miss (compile error, runner error, or non-convergence) it feeds the output\n",
"    back and asks you to FIX and RE-EMIT the FULL .cpp and runner. This validating\n",
"    runner ALWAYS runs for validation, regardless of the harness-deliverable choice.\n",
"    That codegen.md choice governs only what is SHIPPED, and its DEFAULT is to ALSO\n",
"    deliver a CLEAN usage-example script (the validation harness is NOT shipped by\n",
"    default). The usage example is written only after the validator PASS: do NOT emit\n",
"    it with the .cpp and the runner; after the PASS the generator sends one further\n",
"    message that requests it. Never drop the AI4BAYES_VALIDATE runner.\n",
"\n---\nModel description:\n", description, "\n")
}

# ---------------------------------------------------------------------------
# Validation: compile + run the emitted runner, detect convergence
# ---------------------------------------------------------------------------
# Compile the emitted .cpp, then run its runner and grep for the convergence
# sentinel. Returns list(ok, stage, detail) where stage is one of "compile",
# "no_runner", "convergence", or "converged".
#' @keywords internal
#' @noRd
.ai4b_validate <- function(cpp_path, runner_path, classname, verbose = FALSE) {
    # ---- 1. compile ----
    comp <- tryCatch({
        # Compile into a THROWAWAY env just to prove it builds -- pass quiet=TRUE
        # so the "Loaded '<Class>' -- run ai4bayescode_doc(<Class>)" hint is NOT
        # printed here (that env is discarded; the promise would be a lie). The
        # real load into the caller's session happens on success in generate().
        ai4bayescode_source(cpp_path, env = new.env(), quiet = TRUE); NULL
    }, error = function(e) conditionMessage(e))
    if (!is.null(comp)) {
        if (verbose) message("  [validate] compile failed")
        return(list(ok = FALSE, stage = "compile", detail = comp))
    }

    # ---- 2. runner present? ----
    if (is.null(runner_path) || is.na(runner_path) || !file.exists(runner_path)) {
        if (verbose) message("  [validate] no runner emitted")
        return(list(ok = FALSE, stage = "no_runner", detail = "no runner emitted"))
    }

    # ---- 3. run the runner; capture stdout+stderr ----
    # Use the ABSOLUTE Rscript from this R's own install -- bare "Rscript" relies
    # on the PATH, which is minimal in RStudio / R.app / cron (Rscript not found
    # there), so the runner would silently never start and the sentinel below
    # would mislabel it "incomplete". R.home("bin")/Rscript always exists.
    rscript <- file.path(R.home("bin"),
                         if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")
    if (!file.exists(rscript)) rscript <- Sys.which("Rscript")   # last-resort PATH lookup

    # The runner compiles its .cpp via a RELATIVE path, but the convention varies:
    # some emit `ai4bayescode_source("<Class>.cpp")` (relative to the runner's
    # OWN dir), others `"<out>/<Class>.cpp"` (relative to the PROJECT ROOT). Run the
    # runner (by ABSOLUTE path, so it is found from any cwd) from its own dir first;
    # if it could not find the .cpp, retry from the parent -- so BOTH conventions
    # work regardless of where the user ran generate() from.
    runner_abs <- normalizePath(runner_path, mustWork = FALSE)
    gen_dir    <- dirname(runner_abs)
    run_from <- function(wd) {
        owd <- getwd()
        o <- tryCatch({
            setwd(wd)
            suppressWarnings(system2(rscript, shQuote(runner_abs),
                                     stdout = TRUE, stderr = TRUE))
        }, error = function(e) paste("runner error:", conditionMessage(e)))
        setwd(owd); o
    }
    out     <- run_from(gen_dir)
    out_txt <- paste(out, collapse = "\n")
    cpp_missing <- !grepl("AI4BAYES_VALIDATE", out_txt) &&
        grepl("neither an existing file nor recognizable|does not exist|[Cc]annot find",
              out_txt)
    if (cpp_missing) {                                # runner used a root-relative cpp path
        out2     <- run_from(dirname(gen_dir))
        out2_txt <- paste(out2, collapse = "\n")
        if (grepl("AI4BAYES_VALIDATE", out2_txt) ||
            nchar(trimws(out2_txt)) >= nchar(trimws(out_txt))) {
            out <- out2; out_txt <- out2_txt
        }
    }
    # A failed launch (e.g. Rscript not found -> empty output, non-zero status)
    # is NOT convergence "incomplete"; surface it so the repair loop / user see it.
    st <- attr(out, "status")
    if (!nzchar(trimws(out_txt)) && !is.null(st) && st != 0L)
        out_txt <- paste0("runner error: Rscript exited with status ", st,
                          " and produced no output (could not launch the runner).")

    # ---- 4. convergence sentinel ----
    all_lines <- strsplit(out_txt, "\n", fixed = TRUE)[[1]]
    # Anchor the shown detail on the LAST AI4BAYES_VALIDATE line so trailing stderr
    # noise -- e.g. an arviz / xarray / bottleneck import warning under numpy 2.x,
    # emitted AFTER the verdict -- does not bury the R-hat / verdict summary.
    tail_at_sentinel <- function(n) {
        hit <- which(grepl("AI4BAYES_VALIDATE", all_lines))
        if (!length(hit)) return(paste(tail(all_lines, n), collapse = "\n"))
        idx <- hit[length(hit)]
        paste(all_lines[max(1L, idx - n + 1L):idx], collapse = "\n")
    }
    if (grepl("AI4BAYES_VALIDATE:\\s*PASS", out_txt)) {
        if (verbose) message("  [validate] converged")
        return(list(ok = TRUE, stage = "converged", detail = tail_at_sentinel(15L)))
    }
    # No PASS sentinel -> distinguish WHY, rather than always blaming "convergence".
    tail_lines <- tail(all_lines, 40L)
    detail <- paste(tail_lines, collapse = "\n")
    if (grepl("AI4BAYES_VALIDATE:\\s*FAIL", out_txt)) {       # ran to the end; R-hat too high
        if (verbose) message("  [validate] ran but did not converge")
        return(list(ok = FALSE, stage = "convergence", detail = tail_at_sentinel(40L)))
    }
    if (grepl("Execution halted|Error in |Error:|Segmentation fault|terminate called|Abort trap|Traceback \\(most recent|runner error",
              out_txt)) {                                     # compiled but crashed at RUNTIME
        if (verbose) message("  [validate] runner crashed at runtime")
        return(list(ok = FALSE, stage = "runtime", detail = detail))
    }
    if (verbose) message("  [validate] runner did not reach the validate line")
    list(ok = FALSE, stage = "incomplete", detail = detail)   # no PASS, no FAIL, no error
}

# Build the repair user-message fed back to the model after a failed attempt.
#' @keywords internal
#' @noRd
.ai4b_repair_msg <- function(result) {
    if (identical(result$stage, "no_code")) {
        return(paste0(
"No sampler code was emitted. ", result$detail, "\n\n",
"Output the COMPLETE files NOW, and NOTHING else:\n",
"  - the full `.cpp` sampler, and\n",
"  - the full runner.\n",
"Emit EACH as its own fenced code block whose FIRST line is exactly\n",
"`// path: <out>/<file>` (e.g. `// path: ./generated/Model.cpp`). Do NOT write\n",
"any prose, plan, or confirmation before, between, or after the blocks -- output\n",
"ONLY the fenced code blocks. Keep the code complete but concise so it is not cut\n",
"off. The runner MUST print `AI4BAYES_VALIDATE: PASS` (or\n",
"`AI4BAYES_VALIDATE: FAIL maxRhat=<v>`) as its very last line.\n"))
    }
    hint <- switch(result$stage %||% "",
        compile     = "The C++ did NOT COMPILE. Fix the compile error below.",
        runtime     = "The sampler COMPILED but the runner CRASHED at RUNTIME -- this is NOT a convergence problem; fix the C++/runner bug below.",
        incomplete  = paste0("The runner file WAS written and executed, but its output did not ",
                             "contain the `AI4BAYES_VALIDATE` line. This is NOT a file-path / `// path:` / fence problem ",
                             "(the runner was found and run) -- do NOT change the markers. Find why the runner did not ",
                             "run to its final `cat(\"AI4BAYES_VALIDATE: ...\")`: an earlier crash, a hang, or (if the ",
                             "detail below is EMPTY) the runner subprocess could not start in this environment."),
        convergence = "The runner ran to completion but rank-R-hat was too high (true non-convergence) -- fix the sampler/model.",
        classname   = "The class name differs from the name the user set (not compiled or run).",
        "The generated sampler did not pass automated validation.")
    paste0(
"Validation FAILED at stage `", result$stage, "`. ", hint, "\n",
"Details below:\n\n",
"-----\n", result$detail, "\n-----\n\n",
"Please FIX the problem and RE-EMIT the FULL corrected files (do NOT send a diff\n",
"or only the changed lines). Emit the complete `.cpp` sampler AND the complete\n",
"R runner, each as a fenced code block whose first line is\n",
"`// path: <out>/<file>` (",
if (identical(result$stage, "classname")) "the file names given above"
else "the same paths as before", "). The runner MUST still print\n",
"`AI4BAYES_VALIDATE: PASS` (or `AI4BAYES_VALIDATE: FAIL maxRhat=<v>`) as its very\n",
"last line so the generator can re-check convergence.\n")
}

# Build the message sent after a validator PASS. It requests the usage example,
# which codegen_r_runner.md / codegen_python_runner.md (Sec.9, item 4) prescribe
# only after the PASS; `classname` is the class of the validated .cpp.
#' @keywords internal
#' @noRd
.ai4b_example_msg <- function(backend, output_path, classname) {
    ex <- c(if (backend %in% c("R", "both")) sprintf("`%s/example_%s.R`", output_path, classname),
            if (backend %in% c("Python", "both")) sprintf("`%s/example_%s.py`", output_path, classname))
    paste0(
"Validation PASSED (`AI4BAYES_VALIDATE: PASS`). If the user chose to ship the full\n",
"runtime validation code, reply without a code block. Otherwise (the default) emit the\n",
"usage example ", paste(ex, collapse = " and "), " now, following the\n",
"'Usage-example template' section of codegen_r_runner.md / codegen_python_runner.md,\n",
"each as a fenced code block whose first line is `// path: <out>/<file>`. Emit only the\n",
"example file(s): the validated .cpp and runner are final, and no other block of this\n",
"reply is written.\n")
}

# Check the emitted sampler against a class name the user set: the .cpp must be
# `<classname>.cpp`, and any class exposed with class_<...>("Name") must include
# `classname`. Returns NULL when the names match (or no .cpp was written; the
# validator reports that), else a failed result list(ok, stage, detail).
#' @keywords internal
#' @noRd
.ai4b_check_classname <- function(cpp_path, classname, backend) {
    if (is.na(cpp_path) || !file.exists(cpp_path)) return(NULL)
    got     <- sub("[.]cpp$", "", basename(cpp_path))
    exposed <- .ai4b_exposed_class_names(
        paste(readLines(cpp_path, warn = FALSE), collapse = "\n"))
    if (identical(got, classname) && (!length(exposed) || classname %in% exposed))
        return(NULL)
    runners <- c(if (backend %in% c("R", "both")) sprintf("run_%s.R", classname),
                 if (backend %in% c("Python", "both")) sprintf("run_%s.py", classname))
    list(ok = FALSE, stage = "classname", detail = paste0(
        "The user set the class name `", classname, "`, but the emitted sampler is `",
        basename(cpp_path), "`",
        if (length(exposed)) paste0(" and exposes `", paste(exposed, collapse = "`, `"), "`"),
        ". Use `", classname, "` EXACTLY: in the class declaration, in the module(s) ",
        "(RCPP_MODULE / PYBIND11_MODULE), and in the file names `", classname, ".cpp` and `",
        paste(runners, collapse = "` / `"), "`."))
}

# ---------------------------------------------------------------------------
# .ai4b_prompt(): pure prompt builder (internal)
# ---------------------------------------------------------------------------
#' Assemble the AI4BayesCode codegen prompt (no network)
#'
#' Builds the system + user prompt for natural-language -> sampler code, from the
#' bundled skill corpus and a set of settings. Pure and offline.
#'
#' @param model_description Model description (string) or a `.txt`/`.md` path.
#' @param backend `"both"` (default -- ONE .cpp usable from BOTH R and Python),
#'   `"R"`, or `"Python"`.
#' @param output_path Output folder the generated files target.
#' @param classname C++/Rcpp class name; default derived from the description.
#' @param priors `"noninformative"` (default), `"weakly"`, `"interactive"`, or a
#'   named list of parameter -> prior.
#' @param max_attempts Max generation attempts to instruct (default 5).
#' @param include_skills If `TRUE`, inline the backend skill subset into the system
#'   prompt (for a single-shot completion). If `FALSE` (default), `start.md`-anchored.
#' @param skills Optional skill file names to inline (overrides the default subset).
#' @param confirm_model If `TRUE`, instruct the model to confirm its understanding of
#'   the model (likelihood, parameters, priors) via `ask_user` before writing any code.
#' @param classname_fixed `TRUE`: `classname` is used exactly; `FALSE`: the model may
#'   replace a generic name. `NULL` (default) -> `TRUE` when `classname` is given.
#' @return A list with `system`, `user`, `classname`, `backend`, `skills`.
#' @noRd
.ai4b_prompt <- function(model_description,
                            backend        = c("both", "R", "Python"),
                            output_path    = "./generated",
                            classname      = NULL,
                            priors         = "noninformative",
                            max_attempts   = 5L,
                            include_skills = FALSE,
                            skills         = NULL,
                            confirm_model  = FALSE,
                            classname_fixed = NULL) {
    if (is.null(classname_fixed)) classname_fixed <- !is.null(classname)
    backend <- .ai4b_norm_backend(backend)
    backend <- match.arg(backend)
    if (is.character(model_description) && length(model_description) == 1L &&
        !grepl("\n", model_description, fixed = TRUE) &&
        grepl("\\.(txt|md)$", model_description, ignore.case = TRUE) &&
        (file.exists(model_description) || !grepl("[[:space:]]", model_description))) {
        # An existing .txt/.md file is read even when its path has a space (a
        # Windows profile or OneDrive folder). Without whitespace it was meant
        # as a path either way: falling through would silently use the PATH
        # ITSELF as the model description, around "/no/such/file.md".
        if (!file.exists(model_description)) {
            stop("`model_description` looks like a file path but no such file ",
                 "exists: ", model_description, call. = FALSE)
        }
        model_description <- paste(readLines(model_description, warn = FALSE,
                                             encoding = "UTF-8"), collapse = "\n")
    }
    if (!is.character(model_description) || length(model_description) != 1L ||
        !nzchar(model_description)) {
        stop("`model_description` must be a non-empty model description.", call. = FALSE)
    }
    if (is.null(classname)) classname <- .ai4b_derive_class_name(model_description)

    framing <- paste0(
"You are an expert Bayesian statistician + C++ engineer using the AI4BayesCode\n",
"header-only library to generate a stateful, modular Bayesian sampler. Follow the\n",
"AI4BayesCode workflow exactly.\n\n")

    if (include_skills) {
        used <- if (is.null(skills)) .ai4b_default_skill_set(backend) else skills
        blocks <- vapply(used, function(s) {
            txt <- .ai4b_skill(s)
            if (!nzchar(txt)) "" else paste0("\n\n===== SKILL: ", s, " =====\n", txt)
        }, "")
        system <- paste0(framing, "Skill corpus (read in order):", paste(blocks, collapse = ""))
    } else {
        used <- "start.md"
        system <- paste0(framing,
            "Entry point (read FIRST; load further skills on demand):\n\n",
            "===== SKILL: start.md =====\n", .ai4b_skill("start.md"))
    }
    list(system = system,
         user = .ai4b_build_user(model_description, backend, output_path, classname,
                                 priors, max_attempts, confirm_model, classname_fixed),
         classname = classname, backend = backend, skills = used)
}

# ---------------------------------------------------------------------------
# Result printing + code extraction
# ---------------------------------------------------------------------------
#' Compact print for an ai4bayescode_generate result
#'
#' Shows only the verdict + written file paths. Printing the raw list would dump
#' the entire transcript, the full prompt (the whole start.md system message), and
#' every generated file into the console; the heavy fields stay accessible by name
#' (`x$transcript`, `x$prompt`, `x$files`, `x$validation`).
#'
#' @param x An `ai4bayescode_generate` result (from [ai4bayescode_generate]).
#' @param ... Unused.
#' @return `x`, invisibly.
#' @exportS3Method base::print
print.ai4bayescode_generate <- function(x, ...) {
    files <- if (is.null(x$files)) character(0) else x$files
    stage <- x$validation$stage %||% NA_character_
    head  <- if (isTRUE(x$validated)) "validated"
             else sprintf("NOT validated (stage=%s)", stage)
    head  <- sprintf("%s, attempts=%s", head, x$attempts %||% NA)
    cat(sprintf("<ai4bayescode_generate: %s; %d file(s)>\n", head, length(files)))
    for (f in files) cat("    ", f, "\n", sep = "")
    cat("    (transcript / prompt / code omitted here -- read x$transcript, ",
        "x$prompt, or the written files)\n", sep = "")
    invisible(x)
}

#' @keywords internal
#' @noRd
.ai4b_extract_code <- function(text) {
    fences <- gregexpr("(?s)```[A-Za-z]*\\n.*?```", text, perl = TRUE)
    blocks <- regmatches(text, fences)[[1]]
    out <- list()
    for (b in blocks) {
        body <- sub("(?s)^```[A-Za-z]*\\n", "", b, perl = TRUE)
        body <- sub("(?s)```$", "", body, perl = TRUE)
        lines <- strsplit(body, "\n", fixed = TRUE)[[1]]
        ph <- NA_character_; marker_idx <- NA_integer_
        for (i in head(seq_along(lines), 3L)) {
            hl <- lines[i]
            # The rest of the line, not just its first word: a Windows path
            # often holds a space ("C:/Users/John Smith/...", "OneDrive - Org").
            m <- regmatches(hl, regexec("path:\\s*(.*?)\\s*(\\*/|-->)?\\s*$", hl, perl = TRUE))[[1]]
            if (length(m) >= 2L && nzchar(m[2])) {
                ph <- m[2]
                # Strip the routing-marker line so it never leaks into the written
                # file -- ONLY when it is a comment-style directive (`// path:` or
                # `# path:`), never a genuine code line. A `// path:` header is a
                # harmless C++ comment but an R/Python SYNTAX ERROR ("unexpected
                # '/'"), so writing it verbatim crashes any .R/.py runner whose
                # marker used `//` (which the model does slip into under repair).
                if (grepl("^\\s*(//+|#+)\\s*path:", hl)) marker_idx <- i
                break
            }
        }
        if (!is.na(marker_idx)) lines <- lines[-marker_idx]
        out[[length(out) + 1L]] <- list(path = ph, code = paste(lines, collapse = "\n"))
    }
    out
}

# ---------------------------------------------------------------------------
# LLM registry + resolution (LLM-agnostic by design)
# ---------------------------------------------------------------------------
#' Supported LLMs for ai4bayescode_generate()
#'
#' The AI4BayesCode skill corpus is LLM-agnostic. `LLM` is resolved through this
#' registry to a (provider, model id). The Anthropic (Claude) provider is fully
#' implemented; others are an extension point.
#' @return A data.frame with `name`, `provider`, `model_id`, `implemented`, and
#'   `effort_levels` (comma-separated valid effort/reasoning levels for that model;
#'   empty = the model has no effort knob, e.g. Haiku).
#' @export
ai4bayescode_models <- function() {
    data.frame(
        # OpenAI: only the code-specialized model -- generate() is a pure codegen
        # task, so the general gpt-5.5 is never the right pick and is omitted.
        name = c("claude-opus-4-8", "claude-opus-4-7", "claude-sonnet-4-6",
                 "claude-haiku-4-5", "gpt-5.5-codex"),
        provider = c("anthropic", "anthropic", "anthropic", "anthropic",
                     "openai"),
        model_id = c("claude-opus-4-8", "claude-opus-4-7", "claude-sonnet-4-6",
                     "claude-haiku-4-5", "gpt-5.5-codex"),
        implemented = c(TRUE, TRUE, TRUE, TRUE, TRUE),
        # Valid effort levels differ PER MODEL: xhigh is Opus 4.7+; max not on
        # Sonnet 4.5/Haiku; Haiku 4.5 has no effort knob; OpenAI uses minimal..high.
        effort_levels = c("low,medium,high,xhigh,max", "low,medium,high,xhigh,max",
                          "low,medium,high,max", "",
                          "minimal,low,medium,high"),
        stringsAsFactors = FALSE)
}

# Valid effort levels for a model: NULL = unknown model (cannot validate);
# character(0) = known model with NO effort knob; else the valid levels.
#' @keywords internal
#' @noRd
.ai4b_model_effort_levels <- function(model) {
    m <- ai4bayescode_models()
    hit <- which(m$model_id == model | m$name == model)
    if (!length(hit)) return(NULL)
    lv <- m$effort_levels[hit[1]]
    if (!nzchar(lv)) return(character(0))
    trimws(strsplit(lv, ",", fixed = TRUE)[[1]])
}

#' @keywords internal
#' @noRd
.ai4b_resolve_llm <- function(LLM) {
    m <- ai4bayescode_models()
    key <- tolower(trimws(LLM))
    key <- sub("^claude[ -]", "claude-", key)
    key <- gsub("[ ]+", "-", key)
    key <- sub("-(max|xhigh|high|medium|low|fast)$", "", key)   # strip effort/speed suffix
    if (key == "codex") key <- "gpt-5.5-codex"                  # back-compat alias
    cand <- unique(c(key, gsub("\\.", "-", key)))
    for (k in cand) {
        hit <- which(tolower(m$name) == k | tolower(m$model_id) == k)
        if (length(hit)) return(list(provider = m$provider[hit[1]],
                                     model = m$model_id[hit[1]],
                                     implemented = m$implemented[hit[1]]))
    }
    # Not in models(). Resolving anyway is deliberate -- a provider model that
    # ships after this table was written must stay usable. But a TYPO
    # ("gpt-5.5" for "gpt-5.5-codex") resolves just as happily and comes back
    # as a provider-side error that never mentions the name, so say so here.
    prov <- if (grepl("^(gpt|codex|openai)", key)) "openai"
            else if (grepl("^(gemini|google)", key)) "google"
            else "anthropic"
    warning("'", LLM, "' is not in ai4bayescode_models(); dispatching to ",
            prov, " as named. If that is a typo the provider will reject it ",
            "-- run ai4bayescode_models() to see the selectable models.",
            call. = FALSE)
    list(provider = prov, model = LLM, implemented = (prov %in% c("anthropic", "openai")))
}

#' @keywords internal
#' @noRd
.ai4b_provider_key <- function(provider) {
    if (provider == "anthropic") {
        # API key (pay-per-token) OR a Claude subscription OAuth token (Bearer):
        # ANTHROPIC_API_KEY first, else ANTHROPIC_AUTH_TOKEN (e.g. from
        # `claude setup-token` -- billed to your subscription, not per-token).
        k <- Sys.getenv("ANTHROPIC_API_KEY", unset = "")
        if (!nzchar(k)) k <- Sys.getenv("ANTHROPIC_AUTH_TOKEN", unset = "")
        return(k)
    }
    env <- switch(provider, openai = "OPENAI_API_KEY", google = "GOOGLE_API_KEY",
                  "ANTHROPIC_API_KEY")
    Sys.getenv(env, unset = "")
}

# Mask a key for display: a short prefix + the last 4 chars, never the full
# secret. Used by the key helpers and the verbose billing line.
#' @keywords internal
#' @noRd
.ai4b_mask_key <- function(key) {
    if (is.null(key) || !nzchar(key)) return("<empty>")
    n <- nchar(key)
    if (n <= 10L) return(paste0(substr(key, 1L, 2L), "..."))
    paste0(substr(key, 1L, 6L), "...", substr(key, n - 3L, n))
}

# Human-readable guidance appended to a 429 / rate-limit error ("" for any other
# error). A Claude *subscription* OAuth token (sk-ant-oat...) gets a specific note,
# because Anthropic restricts those for direct API use.
#' @keywords internal
#' @noRd
.ai4b_rate_limit_hint <- function(api_key, err_msg) {
    m <- tolower(err_msg %||% "")
    if (!grepl("429|rate_limit|too many requests", m)) return("")
    if (grepl("^sk-ant-oat", api_key %||% "")) {
        paste0(
            "\n  NOTE: this looks like a Claude SUBSCRIPTION key (from `claude setup-token`). ",
            "This 429 may be because subscription keys can be rate-limited for API use -- ",
            "if it keeps happening, try a regular API key instead ",
            "(sk-ant-api03...; see https://console.anthropic.com/settings/keys).")
    } else {
        paste0("\n  NOTE: rate limit hit -- wait a bit before retrying.")
    }
}

#' Set an LLM provider API key for this session
#'
#' Stores `key` in the provider's environment variable for the CURRENT R
#' session only (via [base::Sys.setenv]). It is **NOT written to disk** and does
#' not persist across sessions; the key is never printed in full. After this,
#' [ai4bayescode_generate()] picks the key up automatically whenever its
#' `API_key` argument is left `NULL` -- you no longer have to pass it on every
#' call (you still can, to override per call).
#'
#' @param key Non-empty API-key string (e.g. `"sk-ant-..."`). Placeholder
#'   forms containing `...`, `<>`, or "YOUR KEY" are REJECTED on purpose, so a
#'   copied-but-unedited example fails loudly instead of being stored as a key.
#'   A Claude subscription key (`"sk-ant-oat..."` from `claude setup-token`) is
#'   detected from the `sk-ant-oat` prefix, but subscription keys may be
#'   rate-limited for API use (a 429) -- if that happens, try a regular API key
#'   (`"sk-ant-api03..."` from https://console.anthropic.com/settings/keys).
#' @param provider One of `"anthropic"`, `"openai"` -- the providers
#'   `ai4bayescode_models()` can dispatch to.
#' @param check If `TRUE` (default), verify the key with a minimal API call
#'   (Anthropic only) and warn if it is rejected; `FALSE` stores it unchecked.
#' @return Invisibly, the provider name.
#' @seealso [ai4bayescode_key_status()], [ai4bayescode_generate()]
#' @examples
#' \dontrun{
#' ai4bayescode_set_key("sk-ant-...", "anthropic")
#' ai4bayescode_set_key("sk-...",     "openai")
#' ai4bayescode_generate("Linear regression.", LLM = "gpt-5.5-codex")  # key picked up
#' }
#' @export
ai4bayescode_set_key <- function(key, provider = "anthropic", check = TRUE) {
    # Only providers ai4bayescode_generate() can dispatch to. "google" used
    # to be accepted here and reported as set, while no Google model exists in
    # ai4bayescode_models() -- so the key was stored, confirmed, and then
    # never usable.
    provider <- match.arg(provider, c("anthropic", "openai"))
    if (!is.character(key) || length(key) != 1L || is.na(key) || !nzchar(key))
        stop("`key` must be a single non-empty string.", call. = FALSE)
    if (grepl("\\.\\.\\.|[<>]|YOUR.?KEY", key, ignore.case = TRUE))
        stop("'", key, "' is a PLACEHOLDER from the examples, not a real key.\n",
             "  Replace it with YOUR ", provider, " key",
             switch(provider,
                    anthropic = " -- it starts with 'sk-ant-'; get one at https://console.anthropic.com/settings/keys",
                    openai    = " -- get one at https://platform.openai.com/api-keys",
                    ""), ".", call. = FALSE)
    env <- switch(provider, anthropic = "ANTHROPIC_API_KEY",
                  openai = "OPENAI_API_KEY")
    args <- list(key); names(args) <- env
    do.call(Sys.setenv, args)
    options(ai4bayescode.session_provider = provider)   # menu shows only this provider's models
    message(sprintf("Set %s key for this session (%s). Not saved to disk.",
                    provider, .ai4b_mask_key(key)))
    if (isTRUE(check) && identical(provider, "anthropic"))
        tryCatch(.ai4b_stream_check(API_key = key),
                 error = function(e)
                     message("[warning] streaming self-check failed: ", conditionMessage(e),
                             .ai4b_rate_limit_hint(key, conditionMessage(e))))
    invisible(provider)
}

#' Report which LLM provider keys are set for this session
#'
#' Prints, for each known provider, whether a key is currently visible to
#' [ai4bayescode_generate()] -- from [ai4bayescode_set_key()] or a pre-existing
#' environment variable -- shown masked. The full key is never printed.
#'
#' @return Invisibly, a named logical vector (`provider -> key present`).
#' @seealso [ai4bayescode_set_key()]
#' @export
ai4bayescode_key_status <- function() {
    provs <- c("anthropic", "openai", "google")
    present <- logical(length(provs)); names(present) <- provs
    for (p in provs) {
        k <- .ai4b_provider_key(p)
        present[[p]] <- nzchar(k)
        message(sprintf("  %-10s %s", p,
                        if (nzchar(k)) paste0("set (", .ai4b_mask_key(k), ")") else "not set"))
    }
    invisible(present)
}

# Auth headers for the Anthropic Messages API. An OAuth token (`sk-ant-oat...`,
# from `claude setup-token`) uses Bearer + the oauth beta header and bills to the
# subscription; an API key (`sk-ant-api...`) uses x-api-key (pay-per-token).
#' @keywords internal
#' @noRd
.ai4b_anthropic_headers <- function(token) {
    if (grepl("^sk-ant-oat", token)) {
        c(Authorization = paste("Bearer", token),
          `anthropic-version` = "2023-06-01",
          `anthropic-beta` = "oauth-2025-04-20",
          `content-type` = "application/json")
    } else {
        c(`x-api-key` = token, `anthropic-version` = "2023-06-01",
          `content-type` = "application/json")
    }
}

# ---------------------------------------------------------------------------
# Console prompting (interactive-if-missing + ask_user rendering)
# ---------------------------------------------------------------------------
#' @keywords internal
#' @noRd
.ai4b_latex_map <- c(
  "\\alpha"="\u03b1","\\beta"="\u03b2","\\gamma"="\u03b3","\\delta"="\u03b4",
  "\\epsilon"="\u03b5","\\varepsilon"="\u03b5","\\zeta"="\u03b6","\\eta"="\u03b7",
  "\\theta"="\u03b8","\\vartheta"="\u03b8","\\iota"="\u03b9","\\kappa"="\u03ba",
  "\\lambda"="\u03bb","\\mu"="\u03bc","\\nu"="\u03bd","\\xi"="\u03be","\\pi"="\u03c0",
  "\\rho"="\u03c1","\\sigma"="\u03c3","\\tau"="\u03c4","\\upsilon"="\u03c5",
  "\\phi"="\u03c6","\\varphi"="\u03c6","\\chi"="\u03c7","\\psi"="\u03c8","\\omega"="\u03c9",
  "\\Gamma"="\u0393","\\Delta"="\u0394","\\Theta"="\u0398","\\Lambda"="\u039b",
  "\\Xi"="\u039e","\\Pi"="\u03a0","\\Sigma"="\u03a3","\\Phi"="\u03a6",
  "\\Psi"="\u03a8","\\Omega"="\u03a9",
  "\\sim"="~","\\mid"="|","\\in"="\u2208","\\notin"="\u2209",
  "\\leq"="\u2264","\\le"="\u2264","\\geq"="\u2265","\\ge"="\u2265",
  "\\neq"="\u2260","\\ne"="\u2260","\\approx"="\u2248","\\equiv"="\u2261",
  "\\propto"="\u221d","\\times"="\u00d7","\\cdot"="\u00b7","\\pm"="\u00b1",
  "\\to"="\u2192","\\rightarrow"="\u2192","\\Rightarrow"="\u21d2","\\mapsto"="\u21a6",
  "\\infty"="\u221e","\\partial"="\u2202","\\nabla"="\u2207",
  "\\sum"="\u03a3","\\prod"="\u220f","\\int"="\u222b",
  "\\forall"="\u2200","\\exists"="\u2203","\\cup"="\u222a","\\cap"="\u2229",
  "\\subseteq"="\u2286","\\subset"="\u2282","\\langle"="\u27e8","\\rangle"="\u27e9",
  "\\ldots"="...","\\cdots"="...","\\dotsc"="...","\\dots"="...",
  "\\lVert"="\u2016","\\rVert"="\u2016","\\Vert"="\u2016","\\lvert"="|","\\rvert"="|",
  "\\quad"="  ","\\qquad"="    ")
.ai4b_latex_sup <- c("^{\\top}"="\u1d40","^\\top"="\u1d40","^{-1}"="\u207b\u00b9",
  "^{2}"="\u00b2","^{3}"="\u00b3","^{T}"="\u1d40","^2"="\u00b2","^3"="\u00b3","^T"="\u1d40")

# Render the model's LaTeX (display math) as plain text a bare console can show.
# Not a LaTeX engine -- just the stats notation the elicitation prompts use.
# Non-LaTeX text passes through unchanged.
#' @keywords internal
#' @noRd
.ai4b_strip_code_fences <- function(text) {
    # Replace fenced ```...``` code blocks with a one-line placeholder so the
    # model's PROSE shows in the console but long C++/R source does not flood it
    # (the full code is in the output files + transcript).
    gsub("(?s)```.*?```",
         "\n  [... code omitted -- written to the output files ...]\n",
         text, perl = TRUE)
}

#' @keywords internal
#' @noRd
.ai4b_latex_to_console <- function(s) {
    if (length(s) != 1L || is.na(s)) return(s)
    if (!grepl("\\", s, fixed = TRUE) && !grepl("$", s, fixed = TRUE)) return(s)
    t <- s
    t <- gsub("\\\\(?:begin|end)\\{[^}]*\\}", "", t, perl = TRUE)
    t <- gsub("\\\\\\\\\\[[^][]*\\]", "\n", t, perl = TRUE)  # \\[2pt] line break + spacing
    t <- gsub("$$", "\n", t, fixed = TRUE)
    t <- gsub("\\[", "\n", t, fixed = TRUE)
    t <- gsub("\\]", "\n", t, fixed = TRUE)
    t <- gsub("\\(", "", t, fixed = TRUE); t <- gsub("\\)", "", t, fixed = TRUE)
    t <- gsub("$", "", t, fixed = TRUE)
    t <- gsub("\\\\", "\n", t, fixed = TRUE)        # LaTeX line break
    t <- gsub("&", "", t, fixed = TRUE)             # alignment
    t <- gsub("\\\\(?:left|right|bigg|Bigg|big|Big)\\b", "", t, perl = TRUE)
    t <- gsub("\\\\(?:text|mathrm|mathbf|mathsf|mathtt|operatorname|hat|bar|tilde|widehat|widetilde|vec|boldsymbol|overline|underline)\\{([^{}]*)\\}", "\\1", t, perl = TRUE)
    t <- gsub("\\mathbb{R}", "\u211d", t, fixed = TRUE)
    t <- gsub("\\mathbb{N}", "\u2115", t, fixed = TRUE)
    t <- gsub("\\mathbb{Z}", "\u2124", t, fixed = TRUE)
    t <- gsub("\\mathbb{E}", "E", t, fixed = TRUE)
    t <- gsub("\\\\math(?:cal|bb|frak|scr)\\{([^{}]*)\\}", "\\1", t, perl = TRUE)
    t <- gsub("\\\\frac\\{([^{}]*)\\}\\{([^{}]*)\\}", "(\\1)/(\\2)", t, perl = TRUE)
    t <- gsub("\\\\sqrt\\{([^{}]*)\\}", "sqrt(\\1)", t, perl = TRUE)
    ks <- names(.ai4b_latex_sup); ks <- ks[order(nchar(ks), decreasing = TRUE)]
    for (k in ks) t <- gsub(k, .ai4b_latex_sup[[k]], t, fixed = TRUE)
    t <- gsub("\\top", "\u1d40", t, fixed = TRUE)
    km <- names(.ai4b_latex_map); km <- km[order(nchar(km), decreasing = TRUE)]
    for (k in km) t <- gsub(k, .ai4b_latex_map[[k]], t, fixed = TRUE)
    t <- gsub("\\\\[,;:! ]", " ", t, perl = TRUE)        # thin/medium spaces
    t <- gsub("\\\\([A-Za-z]+)", "\\1", t, perl = TRUE)  # residual \cmd -> word
    t <- gsub("\\", "", t, fixed = TRUE)
    t <- gsub("[{}]", "", t, perl = TRUE)
    ln <- strsplit(t, "\n", fixed = TRUE)[[1]]
    ln <- sub("[ \t]+$", "", gsub("[ \t]+", " ", ln))
    t <- paste(ln, collapse = "\n")
    t <- gsub("\n{3,}", "\n\n", t, perl = TRUE)
    sub("^\n+|\n+$", "", t)
}

#' @keywords internal
#' @noRd
.ai4b_console_ask <- function(prompt, options = NULL, default = NULL) {
    prompt <- .ai4b_latex_to_console(prompt)
    if (!is.null(options) && length(options)) {
        cat(prompt, "\n", sep = "")
        ch <- utils::menu(as.character(options))
        if (ch == 0L) return(if (!is.null(default)) default else options[[1]])
        return(options[[ch]])
    }
    dtxt <- if (!is.null(default) && nzchar(default)) sprintf(" [%s]", default) else ""
    ans <- readline(paste0(prompt, dtxt, ": "))
    if (!nzchar(ans) && !is.null(default)) default else ans
}

# Answer to the model's ask_user call in a non-interactive run: no console read
# (menu() stops outside an interactive session, and readline() returns "").
.ai4b_noninteractive_answer <- paste(
    "No user is available (non-interactive run): settle this question with the",
    "default the skills document (their recommended option where they give one),",
    "list the decision at the top of your final message, and continue without",
    "asking again.")

#' @keywords internal
#' @noRd
.ai4b_noninteractive_ask <- function(prompt, options = NULL, default = NULL)
    .ai4b_noninteractive_answer

# The ask_user tool the model calls to elicit priors / clarify in the console.
#' @keywords internal
#' @noRd
.ai4b_ask_user_tool <- function() {
    list(list(
        name = "ask_user",
        description = paste(
            "Ask the user a clarifying question in their console, especially to ELICIT",
            "the PRIOR for each model parameter. Provide `question`; optionally",
            "`options` (allowed answers, shown as a menu)."),
        input_schema = list(
            type = "object",
            properties = list(
                question = list(type = "string"),
                options  = list(type = "array", items = list(type = "string"))),
            required = list("question"))))
}

# Read-only file tools -- let the model read the installed package's canonical
# reference material ON DEMAND (like Claude Code's Read / Grep / Glob), so the
# skills' "see examples/GaussianLocationScale.cpp" actually works instead of the
# model guessing the API. Restricted to the AI4BayesCode tree (examples/, skills/,
# include/, blocks_local/). Returned alongside ask_user in the tools list.
#' @keywords internal
#' @noRd
.ai4b_agent_tools <- function() {
    c(.ai4b_ask_user_tool(), list(
        list(name = "read_file",
             description = paste(
                 "Read a file from the installed AI4BayesCode package -- its reference",
                 "`examples/*.cpp` (worked, compiling samplers), `skills/*.md`, and",
                 "`include/AI4BayesCode/*.hpp` headers. READ the reference example a skill",
                 "points to (e.g. 'examples/GaussianLocationScale.cpp') BEFORE writing code;",
                 "do not guess an API you can read."),
             input_schema = list(type = "object",
                 properties = list(path = list(type = "string",
                     description = "package-relative, e.g. 'examples/GaussianLocationScale.cpp'")),
                 required = list("path"))),
        list(name = "grep",
             description = paste(
                 "Regex-search file CONTENTS across the installed AI4BayesCode package.",
                 "Returns `path:line: text`. Use to find which example/header uses a",
                 "symbol or block (e.g. pattern='joint_nuts_block', glob='examples/*.cpp')."),
             input_schema = list(type = "object",
                 properties = list(pattern = list(type = "string"),
                                   glob = list(type = "string",
                     description = "restrict search, default 'examples/*.cpp'")),
                 required = list("pattern"))),
        list(name = "glob",
             description = paste(
                 "List files in the installed AI4BayesCode package matching a glob, e.g.",
                 "'examples/*.cpp', 'skills/*.md', 'include/AI4BayesCode/*.hpp'."),
             input_schema = list(type = "object",
                 properties = list(pattern = list(type = "string")),
                 required = list("pattern")))))
}

#' @keywords internal
#' @noRd
.ai4b_pkg_root <- function() {
    r <- tryCatch(system.file(package = "AI4BayesCode"), error = function(e) "")
    if (is.null(r) || !nzchar(r)) NA_character_ else normalizePath(r, mustWork = FALSE)
}

# Base dir for a whitelisted read-only tool path, by its top-level prefix:
# project-local blocks under the CWD, downloaded blocks under the user-global
# store, everything else under the installed package root.
#' @keywords internal
#' @noRd
.ai4b_tool_base <- function(rel, pkg_root) {
    if (grepl("^blocks_local(/|$)", rel)) getwd()
    else if (grepl("^blocks_download(/|$)", rel)) dirname(.ai4b_blocks_dir())
    else pkg_root
}

# Whitelist + escape guard for a read-only tool path.
#' @keywords internal
#' @noRd
.ai4b_safe_pkg_path <- function(rel, root) {
    rel <- gsub("^[./]+", "", rel %||% "")
    if (grepl("\\.\\.", rel) || !nzchar(rel)) return(NULL)
    if (!grepl("^(examples|skills|include|blocks_local|blocks_download)(/|$)", rel)) return(NULL)
    base <- .ai4b_tool_base(rel, root)
    if (length(base) != 1L || is.na(base) || !nzchar(base)) return(NULL)
    p  <- normalizePath(file.path(base, rel), mustWork = FALSE)
    nb <- normalizePath(base, mustWork = FALSE)
    if (!startsWith(p, nb)) return(NULL)
    p
}

# Glob within the whitelisted dirs (supports a single ** for recursion).
#' @keywords internal
#' @noRd
.ai4b_glob_pkg <- function(pattern, root) {
    pattern <- gsub("^[./]+", "", pattern %||% "")
    if (grepl("\\.\\.", pattern) ||
        !grepl("^(examples|skills|include|blocks_local|blocks_download)(/|$)", pattern)) return(character(0))
    base <- .ai4b_tool_base(pattern, root)
    if (length(base) != 1L || is.na(base) || !nzchar(base)) return(character(0))
    if (grepl("\\*\\*", pattern)) {
        b   <- sub("/?\\*\\*.*$", "", pattern)
        ext <- sub("^.*\\*\\*/?", "", pattern)
        list.files(file.path(base, b),
                   pattern = utils::glob2rx(if (nzchar(ext)) ext else "*"),
                   recursive = TRUE, full.names = TRUE)
    } else {
        Sys.glob(file.path(base, pattern))
    }
}

# Execute one read_file / grep / glob tool_use; returns the tool_result string.
#' @keywords internal
#' @noRd
.ai4b_exec_readonly_tool <- function(name, input, root) {
    if (is.na(root))
        return("(AI4BayesCode package not installed; read_file/grep/glob unavailable.)")
    # Strip the install-root prefix by LENGTH, not as a regex: `root` is an
    # absolute path that can contain regex metachars (+, ., (, Windows \).
    rel <- function(f) {
        r <- if (startsWith(f, root)) substring(f, nchar(root) + 1L) else f
        sub("^/", "", r)
    }
    if (identical(name, "read_file")) {
        p <- .ai4b_safe_pkg_path(input$path, root)
        if (is.null(p) || !file.exists(p))
            return(sprintf("read_file: '%s' not found or not allowed (only examples/, skills/, include/, blocks_local/).",
                           input$path %||% ""))
        txt <- tryCatch(readLines(p, warn = FALSE), error = function(e) NULL)
        if (is.null(txt)) return(sprintf("read_file: could not read '%s'.", input$path))
        if (length(txt) > 1400L)
            txt <- c(txt[1:1400], sprintf("... [truncated; %d lines total -- grep for a specific part]",
                                          length(txt)))
        paste(txt, collapse = "\n")
    } else if (identical(name, "grep")) {
        pat <- input$pattern %||% ""
        g   <- input$glob %||% "examples/*.cpp"
        hits <- character(0)
        for (f in .ai4b_glob_pkg(g, root)) {
            ls <- tryCatch(readLines(f, warn = FALSE), error = function(e) character(0))
            m  <- tryCatch(grep(pat, ls, perl = TRUE), error = function(e) integer(0))
            for (k in m) {
                hits <- c(hits, sprintf("%s:%d: %s", rel(f), k, ls[k]))
                if (length(hits) >= 200L) break
            }
            if (length(hits) >= 200L) break
        }
        if (!length(hits)) sprintf("grep: no match for /%s/ in %s", pat, g)
        else paste(c(hits, if (length(hits) >= 200L) "... [capped at 200 hits]"), collapse = "\n")
    } else if (identical(name, "glob")) {
        fs <- vapply(.ai4b_glob_pkg(input$pattern, root), rel, "")
        if (!length(fs)) sprintf("glob: no files match '%s'", input$pattern %||% "")
        else paste(fs, collapse = "\n")
    } else {
        sprintf("(unknown tool '%s')", name)
    }
}

# Flush one finished streamed text block to the console. In the per-block
# (`live = FALSE`) path, prose / model-confirmations are rendered through the
# LaTeX->console map so `$$ ... $$` math is readable instead of raw source;
# code-bearing blocks (``` fences / #include / module macros) print verbatim so
# C++/R source is never mangled by the math substitutions. Idempotent via a
# per-block `flushed` flag; a no-op when `live = TRUE` (already streamed raw).
#' @keywords internal
#' @noRd
.ai4b_flush_text_block <- function(state, i, progress, live = FALSE) {
    if (isTRUE(live)) return(state)
    b <- state$blocks[[i]]
    if (is.null(b) || !identical(b$type, "text") || isTRUE(b$flushed)) return(state)
    state$blocks[[i]]$flushed <- TRUE
    txt <- b$text %||% ""
    if (progress && nzchar(trimws(txt))) {
        # Show the model's PROSE (reasoning, model confirmation -- $$..$$ math
        # rendered readably); replace ONLY the fenced CODE blocks with a short
        # placeholder (the full .cpp / runner is written to the output files +
        # transcript). Progress / ask_user come from other paths.
        shown <- trimws(.ai4b_latex_to_console(.ai4b_strip_code_fences(txt)))
        if (nzchar(shown)) cat("\n", shown, "\n", sep = "")
    }
    state
}

# ---------------------------------------------------------------------------
# Anthropic provider: one request + the agentic ask_user loop
# ---------------------------------------------------------------------------
# Fold ONE parsed Anthropic streaming event into `state` (content blocks +
# stop_reason). Pure except optional live-progress printing. Unit-testable.
#' @keywords internal
#' @noRd
.ai4b_sse_step <- function(state, ev, progress = TRUE, live = FALSE) {
    type <- ev$type
    if (identical(type, "content_block_start")) {
        i <- ev$index + 1L
        cb <- ev$content_block
        state$blocks[[i]] <- list(type = cb$type %||% "text",
                                  text = cb$text %||% "", thinking = cb$thinking %||% "",
                                  signature = cb$signature %||% "", data = cb$data %||% "",
                                  id = cb$id, name = cb$name, partial = "")
        if (progress && identical(cb$type, "thinking")) cat("\n  [thinking] ")
        if (progress && identical(cb$type, "text"))     cat("\n")
        if (progress && identical(cb$type, "tool_use")) cat("\n  [preparing a question] ")
    } else if (identical(type, "content_block_delta")) {
        i <- ev$index + 1L
        d <- ev$delta
        if (identical(d$type, "text_delta")) {
            state$blocks[[i]]$text <- paste0(state$blocks[[i]]$text %||% "", d$text)
            if (progress && live) {
                cat(d$text)                                 # raw token stream (stream_check)
            } else if (progress) {                          # buffer; render at block stop
                state$text_chars <- (state$text_chars %||% 0L) + nchar(d$text %||% "")
                if (state$text_chars >= (state$next_text_dot %||% 0L)) {
                    cat("."); state$next_text_dot <- state$text_chars + 600L
                }
            }
        } else if (identical(d$type, "thinking_delta")) {
            state$blocks[[i]]$thinking <- paste0(state$blocks[[i]]$thinking %||% "", d$thinking)
            state$think_chars <- (state$think_chars %||% 0L) + nchar(d$thinking)
            if (progress && state$think_chars >= (state$next_dot %||% 0L)) {
                cat("."); state$next_dot <- state$think_chars + 400L   # heartbeat
            }
        } else if (identical(d$type, "signature_delta")) {
            # REQUIRED: the thinking block's cryptographic signature. Anthropic
            # rejects (HTTP 400) a follow-up turn whose tool_use-bearing assistant
            # message carries a thinking block stripped of its signature, so it
            # MUST be captured here and re-emitted by .ai4b_sse_finalize().
            state$blocks[[i]]$signature <- paste0(state$blocks[[i]]$signature %||% "", d$signature %||% "")
        } else if (identical(d$type, "input_json_delta")) {
            state$blocks[[i]]$partial <- paste0(state$blocks[[i]]$partial %||% "", d$partial_json)
        }
    } else if (identical(type, "message_delta")) {
        if (!is.null(ev$delta$stop_reason)) state$stop_reason <- ev$delta$stop_reason
    } else if (identical(type, "content_block_stop")) {
        state <- .ai4b_flush_text_block(state, ev$index + 1L, progress, live)
    }
    state
}

# Convert accumulated streaming state into the SAME list(content, stop_reason)
# shape the buffered path returns, so the agent loop is unchanged.
#' @keywords internal
#' @noRd
.ai4b_sse_finalize <- function(state) {
    content <- Filter(Negate(is.null), lapply(state$blocks, function(b) {
        if (is.null(b)) return(NULL)
        if (identical(b$type, "text"))     return(list(type = "text", text = b$text %||% ""))
        if (identical(b$type, "thinking")) {
            tb <- list(type = "thinking", thinking = b$thinking %||% "")
            # Carry the signature so a tool_use turn survives the next request.
            if (nzchar(b$signature %||% "")) tb$signature <- b$signature
            return(tb)
        }
        if (identical(b$type, "redacted_thinking"))
            return(list(type = "redacted_thinking", data = b$data %||% ""))
        if (identical(b$type, "tool_use")) {
            pj  <- if (nzchar(b$partial %||% "")) b$partial else "{}"
            inp <- tryCatch(jsonlite::fromJSON(pj, simplifyVector = FALSE),
                            error = function(e) list())
            return(list(type = "tool_use", id = b$id, name = b$name, input = inp))
        }
        NULL
    }))
    list(content = content, stop_reason = state$stop_reason %||% "end_turn")
}

#' @keywords internal
#' @noRd
.ai4b_anthropic_request <- function(system, messages, model, effort, tools,
                                    api_key, max_tokens, timeout,
                                    stream = TRUE, progress = TRUE, live = FALSE) {
    # Anthropic REQUIRES max_tokens. NULL = "no cap I chose" -> send the model's
    # maximum (64000 for Claude 4.x = effectively unlimited).
    body <- list(
        model = model,
        max_tokens = if (is.null(max_tokens) || is.na(max_tokens)) 64000L else as.integer(max_tokens),
        thinking = list(type = "adaptive"),
        system = list(list(type = "text", text = system,
                           cache_control = list(type = "ephemeral"))),
        messages = messages)
    if (!is.null(effort) && !is.na(effort) && nzchar(effort))
        body$output_config <- list(effort = effort)   # omitted for no-effort models
    if (!is.null(tools)) body$tools <- tools
    build_req <- function(streaming) {
        b <- body; if (streaming) b$stream <- TRUE
        req <- httr2::request("https://api.anthropic.com/v1/messages")
        req <- httr2::req_headers(req, !!!as.list(.ai4b_anthropic_headers(api_key)))
        req <- httr2::req_body_json(req, b, auto_unbox = TRUE)
        # Streaming keeps the socket alive (token + ping events), so a generous
        # cap instead of the buffered "0 bytes for `timeout`s" death that killed
        # long effort=max generations.
        req <- httr2::req_timeout(req, if (streaming) max(timeout, 1800) else timeout)
        # Surface the API's actual error message on 4xx/5xx instead of an opaque
        # "HTTP 400 Bad Request" (e.g. a malformed message or an invalid param).
        req <- httr2::req_error(req, body = function(resp) {
            b <- tryCatch(httr2::resp_body_json(resp), error = function(...) NULL)
            msg <- b$error$message %||% b$message
            if (!is.null(msg)) paste0("anthropic: ", msg) else NULL
        })
        httr2::req_retry(req, max_tries = 4,
            is_transient = function(r) httr2::resp_status(r) %in% c(429, 500, 529))
    }
    if (!isTRUE(stream))
        return(httr2::resp_body_json(httr2::req_perform(build_req(FALSE))))
    # Wait hint: the model can sit silent for many seconds before the first
    # token (it is thinking/generating server-side, longer at higher effort).
    # Fill that gap so the console does not look frozen. Skipped for the live
    # stream-check (which prints its own banner).
    if (progress && !isTRUE(live)) {
        eff <- if (!is.null(effort) && !is.na(effort) && nzchar(effort))
                   sprintf(" (effort=%s)", effort) else ""
        cat(sprintf(
            "\n  [contacting %s%s -- the model is working; this can take a while, please wait ...]\n",
            model, eff))
    }
    tryCatch({
        conn <- httr2::req_perform_connection(build_req(TRUE))
        on.exit(try(close(conn), silent = TRUE), add = TRUE)
        state <- list(blocks = list(), stop_reason = NULL, think_chars = 0L, next_dot = 0L)
        repeat {
            ev <- httr2::resp_stream_sse(conn)
            if (is.null(ev)) break                              # connection closed
            if (is.null(ev$data) || !nzchar(ev$data)) next      # ping / keep-alive
            pd <- tryCatch(jsonlite::fromJSON(ev$data, simplifyVector = FALSE),
                           error = function(e) NULL)
            if (is.null(pd)) next
            if (identical(pd$type, "error"))
                stop(pd$error$message %||% "anthropic stream error", call. = FALSE)
            if (identical(pd$type, "message_stop")) break
            state <- .ai4b_sse_step(state, pd, progress, live)
        }
        # Safety: flush any text block that never received an explicit
        # content_block_stop event (per-block render in the !live path).
        for (j in seq_along(state$blocks))
            state <- .ai4b_flush_text_block(state, j, progress, live)
        if (progress) cat("\n")
        .ai4b_sse_finalize(state)
    }, error = function(e) {
        if (progress) message("[stream interrupted: ", conditionMessage(e),
                              " -- retrying without streaming]")
        httr2::resp_body_json(httr2::req_perform(build_req(FALSE)))
    })
}

#' Quick streaming self-check
#'
#' Sends a tiny one-sentence prompt to the configured LLM with streaming ON and
#' prints the reply token-by-token, so you can confirm the streaming transport
#' works before paying for a full [ai4bayescode_generate()] run. Minimal cost.
#'
#' @param LLM Model id (default `"claude-opus-4-8"`); see [ai4bayescode_models()].
#' @param API_key Optional; defaults to the session key from [ai4bayescode_set_key()].
#' @param effort Optional thinking level; default `NULL` (fast + cheap).
#' @param progress Logical; if `TRUE` (default) print the framing messages
#'   (`Streaming check -> ...` and `[streaming OK] ...`) and stream the reply
#'   token-by-token. If `FALSE`, run the check silently (no console output) --
#'   used by [ai4bayescode_generate()]'s pre-flight when `verbose = FALSE`.
#' @return Invisibly, the parsed `list(content, stop_reason)`.
#' @noRd
.ai4b_stream_check <- function(LLM = "claude-opus-4-8", API_key = NULL,
                               effort = NULL, progress = TRUE) {
    if (!requireNamespace("httr2", quietly = TRUE))
        stop("'httr2' is required for the streaming check.", call. = FALSE)
    llm <- .ai4b_resolve_llm(LLM)
    if (!identical(llm$provider, "anthropic"))
        stop("the streaming check verifies the Anthropic streaming path; '",
             llm$provider, "' is not supported here.", call. = FALSE)
    key <- if (!is.null(API_key) && nzchar(API_key)) API_key
           else .ai4b_provider_key(llm$provider)
    if (is.null(key) || !nzchar(key))
        stop("No API key. Pass API_key= or call ai4bayescode_set_key().", call. = FALSE)
    if (isTRUE(progress))
        message(sprintf("Streaming check -> %s. Reply should appear token-by-token:", llm$model))
    sys  <- "You are a connectivity test. Answer in ONE short sentence."
    msgs <- list(list(role = "user",
                      content = "In one short sentence, confirm you are streaming this reply."))
    t0 <- Sys.time()
    parsed <- .ai4b_anthropic_request(sys, msgs, llm$model, effort, tools = NULL,
                                      api_key = key, max_tokens = 128L, timeout = 60,
                                      stream = TRUE, progress = progress, live = TRUE)
    txt <- paste(vapply(Filter(function(b) identical(b$type, "text"), parsed$content),
                        function(b) b$text, ""), collapse = "")
    if (isTRUE(progress))
        message(sprintf("[streaming OK] %d chars, stop=%s, %.1fs",
                        nchar(txt), parsed$stop_reason %||% "?",
                        as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    invisible(parsed)
}

# ---------------------------------------------------------------------------
# OpenAI provider: Anthropic<->OpenAI shape converters + one request
# ---------------------------------------------------------------------------
# Convert an Anthropic-shaped conversation (the loop's internal representation)
# to the OpenAI Chat Completions `messages` array. The system prompt is prepended
# as a {role:"system"} message. Plain user/assistant strings pass through. An
# assistant turn carrying a tool_use block becomes {role:"assistant", tool_calls}
# and a user turn carrying a tool_result block becomes {role:"tool"}.
#' @keywords internal
#' @noRd
.ai4b_to_openai_msgs <- function(messages, system) {
    out <- list(list(role = "system", content = system))
    for (m in messages) {
        ct <- m$content
        if (is.character(ct)) {                       # plain string passes through
            out[[length(out) + 1L]] <- list(role = m$role, content = ct)
            next
        }
        # content is a list of typed blocks. Detect tool_use / tool_result.
        tu <- Filter(function(b) identical(b$type, "tool_use"), ct)
        tr <- Filter(function(b) identical(b$type, "tool_result"), ct)
        if (length(tr)) {                             # user turn -> role:"tool" message(s)
            for (b in tr) {
                txt <- b$content
                if (!is.character(txt)) txt <- paste(vapply(txt, function(x)
                    if (is.list(x) && !is.null(x$text)) x$text else as.character(x), ""),
                    collapse = "\n")
                out[[length(out) + 1L]] <- list(role = "tool",
                                                tool_call_id = b$tool_use_id,
                                                content = txt)
            }
            next
        }
        # gather any text blocks into a single content string
        text <- paste(vapply(ct, function(b)
            if (identical(b$type, "text")) b$text else "", ""), collapse = "")
        if (length(tu)) {                             # assistant turn with tool_calls
            tool_calls <- lapply(tu, function(b) list(
                id = b$id, type = "function",
                `function` = list(
                    name = b$name,
                    arguments = jsonlite::toJSON(b$input, auto_unbox = TRUE))))
            out[[length(out) + 1L]] <- list(role = m$role,
                                            content = text,   # text or "" alongside calls
                                            tool_calls = tool_calls)
        } else {                                      # plain typed-text turn
            out[[length(out) + 1L]] <- list(role = m$role, content = text)
        }
    }
    out
}

# Convert an OpenAI Chat Completions response (parsed JSON) back to the
# Anthropic-shaped `list(stop_reason, content)` the agentic loop expects. A
# non-empty assistant text -> a {type:"text"} block; each tool_call -> a
# {type:"tool_use"} block; stop_reason is "tool_use" iff there are tool_calls.
#' @keywords internal
#' @noRd
.ai4b_from_openai_response <- function(resp) {
    msg <- resp$choices[[1]]$message
    content <- list()
    if (!is.null(msg$content) && is.character(msg$content) && nzchar(msg$content))
        content[[length(content) + 1L]] <- list(type = "text", text = msg$content)
    tcs <- msg$tool_calls
    if (!is.null(tcs) && length(tcs)) {
        for (tc in tcs) {
            args <- tc[["function"]]$arguments
            input <- if (is.character(args) && nzchar(args))
                jsonlite::fromJSON(args, simplifyVector = FALSE) else list()
            content[[length(content) + 1L]] <- list(
                type = "tool_use", id = tc$id,
                name = tc[["function"]]$name, input = input)
        }
    }
    stop_reason <- if (!is.null(tcs) && length(tcs)) "tool_use" else "end_turn"
    list(stop_reason = stop_reason, content = content)
}

# One request to the OpenAI Chat Completions API. ALL Anthropic-shaped tools
# (ask_user, read_file, grep, glob) are converted generically to the OpenAI
# {type:"function", function:{...}} shape, so the agent's file-reading tools work
# through this path too; `reasoning_effort` is sent for reasoning models when
# `effort` is a non-empty string. Mirrors `.ai4b_anthropic_request`'s timeout +
# transient retry. Returns the Anthropic-shaped parsed response.
#' @keywords internal
#' @noRd
.ai4b_openai_request <- function(system, messages, model, effort, tools,
                                 api_key, max_tokens, timeout) {
    openai_tools <- if (!is.null(tools)) lapply(tools, function(t) list(
        type = "function",
        `function` = list(name = t$name, description = t$description,
                          parameters = t$input_schema))) else NULL
    body <- list(
        model = model,
        messages = .ai4b_to_openai_msgs(messages, system))
    # NULL max_tokens -> omit the cap so the model uses its full output budget.
    if (!is.null(max_tokens) && !is.na(max_tokens))
        body$max_completion_tokens <- as.integer(max_tokens)
    if (!is.null(openai_tools)) {
        body$tools <- openai_tools
        body$tool_choice <- "auto"
    }
    if (!is.null(effort) && !is.na(effort) && nzchar(effort))
        body$reasoning_effort <- effort
    req <- httr2::request("https://api.openai.com/v1/chat/completions")
    req <- httr2::req_headers(req,
        Authorization = paste("Bearer", api_key),
        `content-type` = "application/json")
    req <- httr2::req_body_json(req, body, auto_unbox = TRUE)
    req <- httr2::req_timeout(req, timeout)
    req <- httr2::req_retry(req, max_tries = 4,
        is_transient = function(r) httr2::resp_status(r) %in% c(429, 500, 503))
    .ai4b_from_openai_response(httr2::resp_body_json(httr2::req_perform(req)))
}

# `claude -p` CLI transport: render system + conversation as a single prompt,
# shell out to the `claude` CLI, and wrap stdout as a parsed Messages-shaped
# response. Used when no API key is available but the CLI is on PATH (or when the
# caller forces it via use_cli = TRUE). The CLI does not support the ask_user
# tool round-trip, so the returned response is always a terminal end_turn.
#' @keywords internal
#' @noRd
# Built-in tools of the `claude -p` transport: read-only file access, the CLI
# counterpart of the read_file / grep / glob tools of the API transport.
.ai4b_cli_tools <- "Read,Grep,Glob"
# Tools removed on an older CLI that lacks --tools (it then keeps its default set).
.ai4b_cli_deny <- "Bash,Edit,Write,NotebookEdit,WebFetch,WebSearch"

# Directories the `claude -p` session may read besides its working directory
# (which holds blocks_local/): the package root (examples/, skills/, include/)
# and the user-global block store, if it exists.
#' @keywords internal
#' @noRd
.ai4b_cli_dirs <- function() {
    root  <- .ai4b_pkg_root()
    store <- .ai4b_blocks_dir()
    c(if (!is.na(root)) root,
      if (dir.exists(store)) normalizePath(store, mustWork = FALSE))
}

# Prompt text for the `claude -p` transport: the absolute location of each
# package-relative path, and how the API transport's tools and design questions
# map onto the CLI.
#' @keywords internal
#' @noRd
.ai4b_cli_preface <- function() {
    root <- .ai4b_pkg_root()
    tops <- c("examples", "skills", "include", "blocks_local", "blocks_download")
    rows <- vapply(tops, function(top)
        sprintf("  %-17s -> %s/", paste0(top, "/"),
                file.path(.ai4b_tool_base(top, root), top)), "")
    paste0(
        "CLI TRANSPORT. This request runs through the `claude` CLI, which has no ",
        "`read_file`, `grep`, `glob` or `ask_user` tool. Use the built-in Read, Grep and ",
        "Glob tools instead. A package-relative path maps to an absolute path as ",
        "follows:\n", paste(rows, collapse = "\n"), "\n",
        "For example, skills/codegen.md is ", file.path(root, "skills", "codegen.md"),
        ". Read the skills and the reference example that start.md points to BEFORE ",
        "writing code; do not guess an API that the headers or examples show.\n",
        "No user answers questions on this transport: settle every design question with ",
        "the default the skills document (their recommended option where they give one), ",
        "list these decisions at the top of your final message, and do not stop to ask.\n",
        "Files cannot be written and commands cannot be run on this transport. Put every ",
        "deliverable in your FINAL message as fenced code blocks labelled ",
        "`// path: <out>/<file>`; the caller writes and validates them.\n")
}

.ai4b_claude_p_call <- function(system, msgs, model, effort = NULL, timeout = 0) {
    rendered <- vapply(msgs, function(m) {
        ct <- m$content
        if (!is.character(ct)) ct <- paste(vapply(ct, function(b)
            if (is.list(b) && !is.null(b$text)) b$text else "", ""), collapse = "\n")
        paste0(m$role, ": ", ct)
    }, "")
    prompt_text <- paste0(system, "\n\n", .ai4b_cli_preface(), "\n\n",
                          paste(rendered, collapse = "\n\n"))
    has_model <- !is.null(model) && length(model) == 1L && !is.na(model) && nzchar(model)
    if (has_model && !grepl("^[A-Za-z0-9._:\\[\\]-]+$", model, perl = TRUE))
        stop("unexpected characters in the model name '", model, "'", call. = FALSE)
    has_effort <- !is.null(effort) && length(effort) == 1L && !is.na(effort) &&
        nzchar(effort)
    if (has_effort && !grepl("^[a-z]+$", effort))
        stop("unexpected effort level '", effort, "'", call. = FALSE)
    head <- c("-p", if (has_model) c("--model", shQuote(model)))
    dirs <- unlist(lapply(.ai4b_cli_dirs(), function(d) c("--add-dir", shQuote(d))))
    run <- function(args) {
        out <- suppressWarnings(system2("claude", args, input = prompt_text,
                                        stdout = TRUE, stderr = TRUE, timeout = timeout))
        st <- attr(out, "status")
        list(out = out, status = if (is.null(st)) 0L else as.integer(st))
    }
    r <- run(c(head, "--safe-mode", "--tools", .ai4b_cli_tools,
               "--allowedTools", .ai4b_cli_tools,
               if (has_effort) c("--effort", effort), dirs))
    if (r$status != 0L && any(grepl("unknown option", r$out, ignore.case = TRUE)))
        # An older CLI without --safe-mode / --tools / --effort: the same read-only
        # access through the long-standing allow and deny lists.
        r <- run(c(head, "--allowedTools", .ai4b_cli_tools,
                   "--disallowedTools", .ai4b_cli_deny, dirs))
    if (r$status != 0L) {
        if (r$status == 124L && timeout > 0)
            stop(sprintf(paste("`claude -p` did not finish within %d s (raise `timeout`",
                               "to allow a longer CLI call)."), as.integer(timeout)),
                 call. = FALSE)
        # A failed CLI call (e.g. an expired login) is not a model reply: stop
        # with its message instead of re-asking for code.
        msg <- trimws(paste(r$out, collapse = "\n"))
        stop(sprintf("`claude -p` exited with status %s: %s%s", r$status,
                     if (nzchar(msg)) substr(msg, 1L, 2000L) else "(no output)",
                     .ai4b_cli_login_hint),
             call. = FALSE)
    }
    list(stop_reason = "end_turn",
         content = list(list(type = "text", text = paste(r$out, collapse = "\n"))))
}

.ai4b_cli_login_hint <- paste0("\nIf `claude` is not logged in, run `claude` and then ",
                               "/login, or set an API key to use the API instead.")

#' @keywords internal
#' @noRd
.ai4b_no_transport_msg <- function(llm) {
    if (identical(llm$provider, "openai"))
        return(paste0("No OpenAI API key is set for ", llm$model, ". Set one with ",
                      "ai4bayescode_set_key(\"sk-...\", \"openai\") or the OPENAI_API_KEY ",
                      "environment variable (or pass API_key =). The `claude` CLI runs ",
                      "Claude models only."))
    paste0("No Anthropic API key is set and the `claude` CLI is not on the PATH. Either ",
           "set a key with ai4bayescode_set_key(\"sk-ant-...\", \"anthropic\") or the ",
           "ANTHROPIC_API_KEY environment variable (or pass API_key =), or install Claude ",
           "Code and log in (run `claude`, then /login); with no key set, ",
           "ai4bayescode_generate() then uses the CLI.")
}

# Choose the transport: TRUE -> the local `claude` CLI, FALSE -> the provider's API
# (or the injected `responder`). A key selects the API. With no key, Claude models
# run through the CLI if it is on the PATH; otherwise this stops (there is no
# offline fallback). use_cli = TRUE selects the CLI even when a key is set.
#' @keywords internal
#' @noRd
.ai4b_pick_transport <- function(llm, API_key, use_cli, responder) {
    if (!is.null(responder)) return(FALSE)
    have_claude <- nzchar(Sys.which("claude"))
    if (isTRUE(use_cli)) {
        if (!identical(llm$provider, "anthropic"))
            stop("use_cli = TRUE runs Claude models only; ", llm$model, " is a ",
                 llm$provider, " model.", call. = FALSE)
        if (!have_claude)
            stop("use_cli = TRUE but the `claude` CLI is not on the PATH. Install Claude ",
                 "Code and log in (run `claude`, then /login), or set an API key and drop ",
                 "use_cli = TRUE.", call. = FALSE)
        return(TRUE)
    }
    has_key <- is.character(API_key) && length(API_key) == 1L && !is.na(API_key) &&
        nzchar(API_key)
    if (has_key) {
        if (!requireNamespace("httr2", quietly = TRUE))
            stop("The API transport needs the 'httr2' package: install.packages(\"httr2\").",
                 call. = FALSE)
        return(FALSE)
    }
    if (identical(llm$provider, "anthropic") && have_claude) return(TRUE)
    stop(.ai4b_no_transport_msg(llm), call. = FALSE)
}

# One agentic turn: drive the ask_user sub-loop from `msgs` until the model emits
# terminal text (no tool_use). `call` is the transport `function(messages) ->
# parsed`. Returns list(text = <final assistant text>, msgs = <msgs incl this
# turn's assistant/tool exchanges>) so the caller can append a repair message and
# call again for the next attempt.
#' @keywords internal
#' @noRd
.ai4b_anthropic_turn <- function(system, msgs, model, effort, api_key, max_tokens,
                                 timeout, ask, verbose, call, max_subturns = 30L) {
    for (i in seq_len(max_subturns)) {
        parsed  <- call(msgs)
        content <- parsed$content
        tu <- Filter(function(b) identical(b$type, "tool_use"), content)
        if (!length(tu)) {
            txt <- paste(vapply(content, function(b)
                if (identical(b$type, "text")) b$text else "", ""), collapse = "")
            return(list(text = txt, msgs = msgs,
                        truncated = identical(parsed$stop_reason, "max_tokens")))
        }
        root <- .ai4b_pkg_root()
        results <- lapply(tu, function(t) {
            if (identical(t$name, "ask_user")) {
                q <- t$input$question
                opts <- if (!is.null(t$input$options)) unlist(t$input$options) else NULL
                if (verbose) message("[model asks]")
                list(type = "tool_result", tool_use_id = t$id, content = ask(q, options = opts))
            } else {
                if (verbose) message("  [model ", t$name, ": ",
                                     t$input$path %||% t$input$pattern %||% "", "]")
                list(type = "tool_result", tool_use_id = t$id,
                     content = .ai4b_exec_readonly_tool(t$name, t$input, root))
            }
        })
        msgs <- c(msgs, list(list(role = "assistant", content = content),
                             list(role = "user", content = results)))
    }
    stop("ai4bayescode_generate: exceeded ", max_subturns, " conversation turns.", call. = FALSE)
}

# Factor the emitted-text -> files step out of the generate loop so each attempt
# can rewrite files and locate the runner. Returns list(files, cpp_path,
# runner_path); runner_path = first emitted file named `run_*.R`, else the first
# `.R` file not named `example_*`, else NA. `examples = FALSE` writes every block
# except the `example_*` files (the usage example is written only after a PASS);
# `examples = TRUE` writes only the `example_*` blocks.
#' @keywords internal
#' @noRd
.ai4b_write_emitted <- function(txt, output_path, classname, examples = FALSE) {
    dir.create(output_path, showWarnings = FALSE, recursive = TRUE)
    files <- character(0); cpp_path <- NA_character_
    for (blk in .ai4b_extract_code(txt)) {
        path <- blk$path
        if (is.na(path)) {
            # no explicit filename: derive one from the code content
            if (grepl("RCPP_MODULE|PYBIND11_MODULE|#include", blk$code))
                path <- file.path(output_path, paste0(classname, ".cpp"))
            else next
        } else {
            # model-provided filename: confine to output_path via basename() —
            # never honor an absolute path or a ".." that would escape the dir.
            path <- file.path(output_path, basename(path))
        }
        if (grepl("^example_", basename(path)) != isTRUE(examples)) next
        dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
        writeLines(blk$code, path)
        files <- c(files, path)
        if (grepl("\\.cpp$", path)) cpp_path <- path
    }
    runner_path <- {
        b <- basename(files)
        r <- files[grepl("^run_.*[.]R$", b)]
        if (!length(r)) r <- files[grepl("[.]R$", b) & !grepl("^example_", b)]
        if (length(r)) r[1] else NA_character_
    }
    list(files = files, cpp_path = cpp_path, runner_path = runner_path)
}

# ---------------------------------------------------------------------------
# ai4bayescode_generate(): NL -> code, console-interactive
# ---------------------------------------------------------------------------
#' Generate a validated AI4BayesCode sampler from a natural-language description
#'
#' LLM-agnostic NL -> code front door. With `interactive = TRUE` (default in an
#' interactive session), any NULL/empty argument is asked in the console, and the
#' PRIOR for each model parameter is elicited interactively (the LLM asks via an
#' `ask_user` tool). It drives the LLM through the provider's API when a key is
#' set and through the local `claude` CLI otherwise (see `use_cli`),
#' writes the `.cpp` (+ runner) to `output_path`, then runs a MANDATORY
#' validate -> repair-to-convergence loop: each attempt is compiled via
#' [ai4bayescode_source()] and its runner executed; the runner must print
#' `AI4BAYES_VALIDATE: PASS` (max rank-normalized R-hat < 1.05). On any failure the
#' compile / run output is fed back to the model for repair, up to `max_attempts`
#' times. After a PASS, one further turn requests the usage example
#' (`example_<Class>.R` / `.py`). With neither a key nor the CLI it stops with an
#' error that says how to set up either.
#'
#' @section Billing & security:
#' A key bills pay-per-token; it is read from the provider env var (e.g.
#' `ANTHROPIC_API_KEY`), sent only to the provider over TLS, and never logged.
#' Without a key, the `claude` CLI bills the account it is logged in with (e.g. a
#' Claude subscription).
#'
#' @param model_description Model description (string or `.txt`/`.md` path). `NULL`
#'   (default) -> asked interactively.
#' @param classname C++ class name, used exactly as given. `NULL` (default) -> derived
#'   from the description or asked; the LLM may replace a generic derived name
#'   with a descriptive one.
#' @param LLM Friendly model name resolved via [ai4bayescode_models()] (default
#'   `"claude-opus-4-8"`). LLM-agnostic; Claude is the implemented provider.
#' @param effort Reasoning/effort level (default `"high"`; low yields lower-quality
#'   samplers). Validated against the chosen model's own valid levels (see
#'   [ai4bayescode_models()] -- e.g. Opus has `xhigh`/`max`, Haiku has no effort knob,
#'   OpenAI uses `minimal..high`). If `effort` is not a valid level for the model,
#'   you are asked to pick from that model's levels (interactive) or it errors.
#' @param output_path Output folder (default `"./generated"`).
#' @param backend `"R"`, `"Python"`, or `"both"`. `NULL` (the default) means
#'   ask interactively, defaulting to `"both"`; non-interactively it resolves
#'   straight to `"both"`.
#' @param API_key Provider API key. `NULL` (default) -> the provider env var /
#'   [ai4bayescode_set_key()]. With no key, see `use_cli`.
#' @param interactive If `TRUE` (default = [interactive()]), ask for missing
#'   arguments and elicit priors in the console.
#' @param use_cli `FALSE` (default): the provider's API when a key is set,
#'   otherwise the local `claude` CLI (`claude -p`; usage counts against the
#'   account it is logged in with, e.g. a Claude subscription); with neither, an
#'   error. `TRUE` selects the CLI even when a key is set. The CLI has no ask_user
#'   round trip, so on it unspecified priors are non-informative and the model is
#'   not confirmed before coding; the reply lists the design decisions.
#' @param max_attempts Max validate -> repair iterations before an honest failure
#'   (default 5L). Lower it (e.g. 2L) to cap a costly run.
#' @param priors `NULL` (default -> `"interactive"` when interactive, else
#'   `"noninformative"`), `"noninformative"`, `"weakly"`, or a named list.
#' @param confirm_model `NULL` (default -> follows `interactive`). When `TRUE`, the
#'   model must state its understanding (likelihood, parameters, priors) via `ask_user`
#'   and get your approval BEFORE it writes any code; `FALSE` goes straight to code.
#' @param max_tokens Max output tokens per model reply. `NULL` (default) imposes
#'   NO cap you chose -- the model produces up to its maximum (OpenAI: the cap is
#'   omitted entirely; Anthropic requires a number, so the model's max -- 64000 for
#'   Claude 4.x -- is sent). Pass an integer to cap it. Samplers can be long and
#'   hard to size up front, so the default avoids an arbitrary limit; if a reply is
#'   still truncated the generator re-asks for the code for FREE (no attempt spent).
#' @param timeout Request timeout, seconds (default 600).
#' @param verify_stream If `TRUE` (default), run a tiny streaming self-check
#'   (Anthropic only) before the full generation so a broken streaming transport
#'   fails fast and cheap; pass `FALSE` to skip it.
#' @param verbose Print progress (default `TRUE`). Never prints the key.
#' @param ... Advanced/testing hooks: `.responder` (an injectable transport
#'   `function(messages)` returning a parsed response, used to exercise the loop
#'   offline), `.ask` (a console-prompt function override), and `.validate` (an
#'   injectable `function(cpp_path, runner_path, classname, verbose)` returning
#'   `list(ok, stage, detail)`, used to exercise the validate -> repair loop
#'   offline without real compilation).
#' @return Invisibly: `cpp_path`, `files`, `prompt`, `called_api`, `transcript`,
#'   `validated` (did the final attempt pass), `attempts` (number used), and
#'   `validation` (the final `list(ok, stage, detail)`).
#' @seealso [ai4bayescode_models()], [ai4bayescode_source()].
#' @examples
#' \dontrun{
#' # Requires a provider API key (see [ai4bayescode_set_key()]); billed per token.
#' ai4bayescode_set_key("sk-ant-...", "anthropic")
#' res <- ai4bayescode_generate(
#'   "Linear regression y ~ N(X beta, sigma^2), p(beta) propto 1, p(sigma) propto 1/sigma",
#'   classname = "LinReg", backend = "R", interactive = FALSE)
#' res$validated    # TRUE if the generated sampler compiled + converged
#' res$cpp_path     # path to the emitted .cpp
#' }
#' @export
ai4bayescode_generate <- function(model_description = NULL,
                              classname    = NULL,
                              LLM          = NULL,
                              effort       = NULL,
                              output_path  = NULL,
                              backend      = NULL,
                              API_key      = NULL,
                              interactive  = base::interactive(),
                              use_cli      = FALSE,
                              max_attempts = NULL,
                              priors       = NULL,
                              confirm_model = NULL,
                              max_tokens   = NULL,
                              timeout      = 600,
                              verbose      = TRUE,
                              verify_stream = TRUE,
                              ...) {
    dots   <- list(...)
    ask    <- if (!is.null(dots$.ask)) dots$.ask
              else if (isTRUE(interactive)) .ai4b_console_ask
              else .ai4b_noninteractive_ask
    responder <- dots$.responder    # injectable transport for offline testing
    # Environment to load the validated model into on success, so the promised
    # `ai4bayescode_doc(<Class>)` / `new(<Class>, ...)` actually resolve in the
    # user's session (validation itself compiles into a throwaway env).
    caller_env <- parent.frame()

    llm <- .ai4b_resolve_llm(LLM %||% "claude-opus-4-8")

    # ---- interactive-if-missing fill: ONLY ask for a setting the caller did NOT pass ----
    if (interactive) {
        if (is.null(model_description) || !nzchar(model_description))
            model_description <- ask("Model description (text, or path to a .txt)")
        # Pick the LLM model, then its thinking/effort level -- kept consistent
        # with the per-model effort check below (only that model's levels offered).
        # If the user picked a provider via set_key(), show only its models (so an
        # Anthropic key does not surface gpt-5.5-codex, and vice versa). No set_key
        # choice -> show all (a stray env key does NOT filter -- that hid Claude before).
        if (is.null(LLM)) {                        # ask the model ONLY if not provided
            .mdl     <- ai4bayescode_models()
            .sp      <- getOption("ai4bayescode.session_provider", NULL)
            if (!is.null(.sp) && .sp %in% .mdl$provider) .mdl <- .mdl[.mdl$provider == .sp, ]
            .choices <- .mdl$name
            LLM <- ask("LLM model?", options = .choices, default = .choices[1])
        }
        llm <- .ai4b_resolve_llm(LLM %||% "claude-opus-4-8")
    } else if (is.null(model_description) || !nzchar(model_description)) {
        stop("`model_description` is required when interactive = FALSE.", call. = FALSE)
    }

    # ---- transport: chosen as soon as the model is known, so that a missing key /
    # CLI stops here, before the remaining questions. No offline fallback. ----
    if (!llm$provider %in% c("anthropic", "openai")) {
        stop("LLM provider '", llm$provider, "' is not yet implemented. Anthropic (Claude) ",
             "and OpenAI are implemented; see ai4bayescode_models(). The design is ",
             "LLM-agnostic -- add a provider by implementing its request function.",
             call. = FALSE)
    }
    if (is.null(API_key)) API_key <- .ai4b_provider_key(llm$provider)
    use_cli_transport <- .ai4b_pick_transport(llm, API_key, use_cli, responder)

    # A class name passed here or typed at the prompt is used exactly; a derived
    # name (or the accepted default) may be replaced by a descriptive one.
    classname_fixed <- !is.null(classname) && nzchar(classname)

    # ---- interactive-if-missing fill (continued) ----
    if (interactive) {
        lv  <- .ai4b_model_effort_levels(llm$model)
        if (is.null(effort) && length(lv))         # ask effort ONLY if not provided
            effort <- ask("Thinking / effort level?", options = lv,
                          default = if ("high" %in% lv) "high" else lv[length(lv)])
        if (is.null(backend))
            backend <- ask("Backend? (both = ONE .cpp usable from BOTH R and Python)",
                           options = c("both", "R", "Python"), default = "both")
        if (is.null(output_path) || !nzchar(output_path))
            output_path <- ask("Output folder", default = "./generated")
        if (is.null(classname) || !nzchar(classname)) {
            dflt <- .ai4b_derive_class_name(model_description %||% "GeneratedModel")
            classname <- ask("Class name", default = dflt)
            classname_fixed <- nzchar(classname %||% "") && !identical(classname, dflt)
        }
        if (is.null(max_attempts))                 # ask the retry budget ONLY if not provided
            max_attempts <- ask("Max generate->validate attempts?",
                                options = c("5", "10", "20"), default = "5")
    } else {
        if (is.null(backend)) backend <- "both"   # ONE .cpp usable from BOTH R and Python
        if (is.null(output_path)) output_path <- "./generated"
        if (is.null(classname)) classname <- .ai4b_derive_class_name(model_description)
        if (is.null(max_attempts)) max_attempts <- 5L
    }
    # Coerce max_attempts to a positive integer NOW -- the interactive ask returns a
    # STRING ("5"), and it is used in sprintf("%d", ...) at prompt-build time below,
    # which errors ("invalid format '%d'; use format %s for character objects").
    max_attempts <- suppressWarnings(as.integer(max_attempts))
    if (length(max_attempts) != 1L || is.na(max_attempts) || max_attempts < 1L)
        max_attempts <- 5L
    backend <- match.arg(.ai4b_norm_backend(backend), c("R", "Python", "both"))
    if (use_cli_transport) {
        # The CLI has no ask_user round trip, so its prompt takes the non-interactive
        # settings (the configuration the CLI transport is tested with).
        if (identical(priors, "interactive") || isTRUE(confirm_model))
            warning("The `claude` CLI transport has no ask_user round trip, so ",
                    "priors = \"interactive\" and confirm_model = TRUE are not available ",
                    "on it: unspecified priors are non-informative and the model is not ",
                    "confirmed before coding. Set an API key for the interactive flow.",
                    call. = FALSE)
        if (is.null(priors) || identical(priors, "interactive")) priors <- "noninformative"
        confirm_model <- FALSE
    } else {
        if (is.null(priors)) priors <- if (interactive) "interactive" else "noninformative"
        if (is.null(confirm_model)) confirm_model <- isTRUE(interactive)
    }

    # ---- effort: match the chosen model's valid levels; ask if no match ----
    lv <- .ai4b_model_effort_levels(llm$model)
    if (is.null(lv)) {
        # unknown model -> cannot validate; pass `effort` through as-is.
    } else if (!length(lv)) {
        effort <- NA_character_                       # model has no effort knob
    } else if (is.null(effort) || !(effort %in% lv)) {
        if (interactive) {
            if (!is.null(effort) && nzchar(effort))
                message("effort '", effort, "' is not a valid level for ", llm$model, ".")
            dflt <- if ("high" %in% lv) "high" else lv[length(lv)]
            effort <- ask(sprintf("Effort / reasoning level for %s?", llm$model),
                          options = lv, default = dflt)
        } else if (!is.null(effort) && nzchar(effort)) {   # provided but invalid -> error
            stop("effort '", effort, "' is not valid for ", llm$model,
                 "; valid levels: ", paste(lv, collapse = ", "), ".", call. = FALSE)
        } else {                                           # not provided -> default to 'high'
            effort <- if ("high" %in% lv) "high" else lv[length(lv)]
        }
    }

    # ---- build prompt; it inlines ONLY start.md (lazy load) ----
    # start.md is the canonical entry point + phase-by-phase load schedule; it
    # EXPLICITLY says "Do NOT pre-load all of skills/*.md". The model reads each
    # other skill (codegen.md -> codegen_priors -> codegen_cpp -> runner ->
    # validator) ON DEMAND (read_file / grep on the API, the CLI's Read / Grep), so
    # the system prompt is ~6.5k tokens instead of ~150k.
    prompt <- .ai4b_prompt(model_description, backend = backend,
                              output_path = output_path, classname = classname,
                              priors = priors, max_attempts = max_attempts,
                              include_skills = TRUE, skills = "start.md",
                              confirm_model = confirm_model,
                              classname_fixed = classname_fixed)

    # ---- transport `call`: function(messages) -> parsed (Anthropic-shaped) ----
    # `.responder` overrides the transport for BOTH providers (offline testing).
    # The CLI transport is Anthropic-only (Claude CLI); OpenAI uses the API only.
    if (!is.null(responder)) {
        call <- responder
    } else if (use_cli_transport) {
        call <- function(messages)
            .ai4b_claude_p_call(prompt$system, messages, llm$model, effort = effort,
                                timeout = max(as.numeric(timeout), 1800))
    } else {
        tools <- .ai4b_agent_tools()
        if (identical(llm$provider, "openai")) {
            call <- function(messages)
                .ai4b_openai_request(prompt$system, messages, llm$model, effort, tools,
                                     API_key, max_tokens, timeout)
        } else {
            call <- function(messages)
                .ai4b_anthropic_request(prompt$system, messages, llm$model, effort, tools,
                                        API_key, max_tokens, timeout)
        }
    }
    validate_fn <- dots$.validate %||% .ai4b_validate

    if (verbose) {
        bill <- if (use_cli_transport)
            paste0("via the local `claude` CLI",
                   if (!isTRUE(use_cli)) ", since no API key is set",
                   " (usage counts against the account `claude` is logged in with, ",
                   "e.g. your Claude subscription)")
        else if (identical(llm$provider, "openai")) "billed pay-per-token (OpenAI API key)"
        else if (grepl("^sk-ant-oat", API_key))
            "via your Claude subscription (OAuth token; no per-token charge)"
        else "billed pay-per-token (API key)"
        how <- if (use_cli_transport)
                   paste("Design questions take the documented defaults (the CLI has",
                         "no ask_user round trip); the reply lists them.")
               else if (!isTRUE(interactive))
                   paste("Design questions take the documented defaults",
                         "(interactive = FALSE); the reply lists them.")
               else if (identical(priors, "interactive")) "Priors are elicited interactively."
               else ""
        message("Generating via ", llm$model, " (effort=",
                if (is.na(effort)) "n/a" else effort, ") -- ", bill, ".",
                if (nzchar(how)) paste0(" ", how))
    }

    # ---- streaming pre-flight: fail fast if the live stream is broken --------
    if (isTRUE(verify_stream) && identical(llm$provider, "anthropic") &&
        !use_cli_transport && is.null(responder)) {
        tryCatch(
            .ai4b_stream_check(LLM = llm$model, API_key = API_key, effort = NULL,
                               progress = verbose),
            error = function(e)
                # NON-FATAL: the streaming self-check is only a fast-feedback nicety, and
                # the generation ALREADY falls back to non-streaming if the streaming
                # transport is unavailable. A 429 here is a rate-limit on the streaming
                # path (R's httr2 SSE), NOT a bad key -- aborting would needlessly block a
                # generation that would otherwise succeed non-streamed. Warn and continue.
                message("[warning] streaming pre-flight check failed (", conditionMessage(e),
                        "); continuing -- the generation will fall back to non-streaming ",
                        "(pass verify_stream = FALSE to skip this check entirely).",
                        .ai4b_rate_limit_hint(API_key, conditionMessage(e))))
    }

    # ---- validate -> repair-to-convergence loop ----
    # `attempt` counts ONLY replies that produced code and went to the validator;
    # a reply with no code block (the model deferred, or was truncated) is re-asked
    # on a SEPARATE budget (`max_code_retries`) so it never burns a validation
    # attempt -- max_attempts is reserved for real compile/convergence failures.
    max_attempts     <- as.integer(max_attempts)   # already coerced above; kept defensive
    max_code_retries <- 6L
    msgs <- list(list(role = "user", content = prompt$user))
    em <- NULL; txt <- ""; result <- NULL; attempt <- 0L; code_retries <- 0L
    stale <- character(0)
    repeat {
        turn <- tryCatch(
            .ai4b_anthropic_turn(prompt$system, msgs, llm$model, effort, API_key,
                                 max_tokens, timeout, ask, verbose, call = call),
            error = function(e) {
                h <- .ai4b_rate_limit_hint(API_key, conditionMessage(e))   # clear 429/OAuth hint
                if (nzchar(h)) stop(conditionMessage(e), h, call. = FALSE) else stop(e)
            })
        txt  <- turn$text
        msgs <- turn$msgs
        em   <- .ai4b_write_emitted(txt, output_path, classname)
        writeLines(txt, file.path(output_path, paste0(classname, "_transcript.md")))
        if (length(em$files) && length(stale)) {
            unlink(setdiff(stale, em$files))
            stale <- character(0)
        }

        if (!length(em$files)) {
            # No usable code block -- the model deferred the code or was truncated.
            # Re-ask for it WITHOUT spending a validation attempt.
            code_retries <- code_retries + 1L
            result <- list(ok = FALSE, stage = "no_code", detail = paste0(
                "Your response contained no fenced code block, so no file was written",
                if (isTRUE(turn$truncated))
                    " (your output was TRUNCATED at the token limit -- be more concise, or raise max_tokens)"
                else "", "."))
            if (verbose) message("No code in the reply",
                                 if (isTRUE(turn$truncated)) " (truncated at token limit)" else "",
                                 " -- re-asking (free retry ", code_retries, "/", max_code_retries,
                                 ", does not use a validation attempt).")
            if (code_retries > max_code_retries) {
                if (verbose) message("Gave up after ", max_code_retries,
                                     " code-less replies (no validation attempt was spent).")
                break
            }
            msgs <- c(msgs, list(list(role = "assistant", content = txt),
                                 list(role = "user", content = .ai4b_repair_msg(result))))
            next
        }

        # Code was emitted -> this is a real validation attempt.
        attempt <- attempt + 1L
        if (verbose) message("Attempt ", attempt, ": wrote ", length(em$files),
                             " file(s) to ", output_path, "; validating ...")
        result <- if (classname_fixed) .ai4b_check_classname(em$cpp_path, classname, backend)
        if (is.null(result))
            result <- validate_fn(em$cpp_path, em$runner_path, classname, verbose)
        else stale <- em$files     # wrongly named; deleted once the repair is written
        if (isTRUE(result$ok)) {
            if (verbose) message("Attempt ", attempt, ": validation PASSED.")
            # The usage example is written only after the validator PASS
            # (codegen_r_runner.md / codegen_python_runner.md Sec.9, item 4): one
            # further turn requests it, and only its example_* blocks are written.
            if (verbose) message("Requesting the usage example (one further turn) ...")
            cls <- if (is.na(em$cpp_path)) classname else sub("[.]cpp$", "", basename(em$cpp_path))
            ex <- tryCatch(
                .ai4b_anthropic_turn(prompt$system,
                                     c(msgs, list(list(role = "assistant", content = txt),
                                                  list(role = "user", content =
                                                       .ai4b_example_msg(backend, output_path, cls)))),
                                     llm$model, effort, API_key, max_tokens, timeout, ask,
                                     verbose, call = call),
                error = function(e) {
                    if (verbose) message("  (validated; the usage-example request failed: ",
                                         conditionMessage(e), ")")
                    NULL
                })
            if (!is.null(ex)) {
                ex_files <- .ai4b_write_emitted(ex$text, output_path, classname,
                                                examples = TRUE)$files
                em$files <- c(em$files, ex_files)
                txt <- paste0(txt, "\n\n", ex$text)
                writeLines(txt, file.path(output_path, paste0(classname, "_transcript.md")))
                # A usage example is the default deliverable (codegen.md 'Delivered-code
                # validation harness'), and with it the validation runner is deleted on
                # PASS. A reply without an example (the user chose to ship the
                # validation code) keeps the runner.
                runners <- em$files[grepl("^run_.*[.](R|py)$", basename(em$files))]
                if (length(ex_files) && length(runners)) {
                    unlink(runners)
                    em$files <- setdiff(em$files, runners)
                    if (verbose) message("Deleted the validation runner ",
                                         paste(basename(runners), collapse = " and "),
                                         " (the deliverables are the .cpp and the usage example).")
                }
            }
            # Load the validated model into the CALLER's environment so the
            # class name is actually defined in their session (validation only
            # compiled it into a throwaway env). The build is cached by
            # Rcpp::sourceCpp (same code + flags), so this is a fast re-load,
            # NOT a recompile. This is what prints the truthful
            # "Loaded '<Class>' -- run ai4bayescode_doc(<Class>)" hint.
            tryCatch(
                ai4bayescode_source(em$cpp_path, env = caller_env),
                error = function(e) if (verbose) message(
                    "  (compiled + validated, but could not auto-load into your ",
                    "session -- run  ai4bayescode_source(\"", em$cpp_path,
                    "\")  manually: ", conditionMessage(e), ")"))
            break
        }
        if (attempt >= max_attempts) {
            if (verbose) message("Attempt ", attempt, ": validation FAILED at stage `",
                                 result$stage %||% "?", "`; out of attempts.")
            break
        }
        if (verbose) message("Attempt ", attempt, ": validation FAILED at stage `",
                             result$stage %||% "?", "`; repairing.")
        msgs <- c(msgs, list(list(role = "assistant", content = txt),
                             list(role = "user", content = .ai4b_repair_msg(result))))
    }

    invisible(structure(
        list(cpp_path   = em$cpp_path,
             files      = em$files,
             prompt     = prompt,
             called_api = TRUE,
             transcript = txt,
             validated  = isTRUE(result$ok),
             attempts   = attempt,
             validation = result),
        class = c("ai4bayescode_generate", "list")))
}

#' @keywords internal
#' @noRd
`%||%` <- function(a, b) if (is.null(a) || (is.character(a) && !nzchar(a))) b else a

