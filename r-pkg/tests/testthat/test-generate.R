# Offline tests for the NL->code front doors. No network / no API key.
# The agentic ask_user loop is tested with an injected mock transport (.responder)
# and a stub console (.ask), so the loop logic is exercised without a live call.
# The validate->repair loop is exercised with an injected .validate stub so no
# real compilation / Rscript run happens here.

test_that(".ai4b_prompt assembles a start.md-anchored prompt", {
    skip_if(!nzchar(ai4bayescode_skills_path("start.md")), "skills not bundled")
    p <- .ai4b_prompt("Logistic regression: y ~ Bernoulli(sigmoid(X beta)).",
                         backend = "R", output_path = "./gen")
    expect_true(grepl("START HERE", p$system))
    expect_true(grepl("NON-INFORMATIVE", p$user))
    expect_true(nzchar(p$classname))
    expect_identical(p$skills, "start.md")
})

test_that("prompt mandates the AI4BAYES_VALIDATE sentinel", {
    p <- .ai4b_prompt("Poisson GLM", backend = "R")
    expect_true(grepl("AI4BAYES_VALIDATE: PASS", p$user))
    expect_true(grepl("rank-normalized R-hat|posterior::rhat", p$user))
})

test_that("priors = 'interactive' instructs ask_user elicitation", {
    p <- .ai4b_prompt("Poisson GLM", priors = "interactive")
    expect_true(grepl("ask_user", p$user))
    # interactive mode instructs elicitation of the priors (only the missing /
    # ambiguous ones -- the prior-no-re-ask policy), via the ask_user tool.
    expect_true(grepl("ELICIT", p$user))
})

test_that("ai4bayescode_models + LLM resolution", {
    m <- ai4bayescode_models()
    expect_true(all(c("name", "provider", "model_id", "implemented") %in% names(m)))
    expect_identical(AI4BayesCode:::.ai4b_resolve_llm("claude-opus-4-8")$provider, "anthropic")
    # friendly name + effort suffix strip
    r <- AI4BayesCode:::.ai4b_resolve_llm("Claude Opus 4.8 Max")
    expect_identical(r$model, "claude-opus-4-8")
    expect_true(r$implemented)
    g <- AI4BayesCode:::.ai4b_resolve_llm("gpt-5.5")
    expect_identical(g$provider, "openai")
    expect_true(g$implemented)                       # OpenAI provider now implemented
    # an unrecognized provider (google/gemini) is still an extension point
    gg <- AI4BayesCode:::.ai4b_resolve_llm("gemini-2.5-pro")
    expect_identical(gg$provider, "google")
    expect_false(gg$implemented)
})

test_that("ai4bayescode_generate with no key and no claude CLI stops with an error", {
    td <- file.path(tempdir(), "ai4b_gen_off")
    unlink(td, recursive = TRUE)
    # A CLI may exist on this machine, so temporarily blank PATH to hide it.
    old_path <- Sys.getenv("PATH", unset = NA)
    on.exit(if (is.na(old_path)) Sys.unsetenv("PATH") else Sys.setenv(PATH = old_path),
            add = TRUE)
    Sys.setenv(PATH = "")
    expect_error(ai4bayescode_generate("Gaussian location-scale.", classname = "GLS",
                                       output_path = td, backend = "R", interactive = FALSE,
                                       API_key = "", verbose = FALSE),
                 "No Anthropic API key is set and the `claude` CLI")
    expect_false(dir.exists(td))                    # nothing was written
})

test_that("agentic ask_user loop: model asks a prior, host answers, code extracted", {
    td <- file.path(tempdir(), "ai4b_gen_loop")
    unlink(td, recursive = TRUE)
    asked <- character(0)
    # mock transport: turn 1 calls ask_user; turn 2 emits the .cpp
    turn <- 0L
    responder <- function(messages) {
        turn <<- turn + 1L
        if (turn == 1L)
            list(stop_reason = "tool_use", content = list(
                list(type = "text", text = "Eliciting priors."),
                list(type = "tool_use", id = "t1", name = "ask_user",
                     input = list(question = "Prior for beta?",
                                  options = list("non-informative", "weakly")))))
        else
            list(stop_reason = "end_turn", content = list(list(type = "text",
                text = "```cpp\n// path: GenFoo.cpp\n#include <RcppArmadillo.h>\nclass GenFoo {};\n```")))
    }
    ask_stub <- function(prompt, options = NULL, default = NULL) {
        asked <<- c(asked, prompt); "non-informative"
    }
    res <- ai4bayescode_generate("Logistic regression with coefficient beta.",
                             classname = "GenFoo", output_path = td, backend = "R",
                             interactive = FALSE, verbose = FALSE,
                             .responder = responder, .ask = ask_stub,
                             .validate = function(...) list(ok = TRUE))
    expect_true(res$called_api)
    expect_match(res$cpp_path, "GenFoo\\.cpp$")
    expect_true(file.exists(res$cpp_path))
    expect_match(asked[1], "Prior for beta")     # the model's question reached the console
    expect_equal(turn, 3L)                        # ask, code, then the usage-example request
})

test_that("validate-repair loop repairs on attempt 2", {
    td <- file.path(tempdir(), "ai4b_gen_repair")
    unlink(td, recursive = TRUE)
    # transport: each turn emits a .cpp + a runner (terminal end_turn).
    responder <- function(messages) {
        list(stop_reason = "end_turn", content = list(list(type = "text", text = paste0(
            "```cpp\n// path: Foo.cpp\n#include <RcppArmadillo.h>\nclass Foo {};\n```\n",
            "```r\n// path: run_Foo.R\ncat('AI4BAYES_VALIDATE: PASS\\n')\n```"))))
    }
    # .validate: FAIL (compile) on its first call, PASS on its second.
    vcount <- 0L
    validate_stub <- function(cpp_path, runner_path, classname, verbose = FALSE) {
        vcount <<- vcount + 1L
        if (vcount == 1L) list(ok = FALSE, stage = "compile", detail = "boom")
        else list(ok = TRUE)
    }
    res <- ai4bayescode_generate("Model with parameter mu.",
                             classname = "Foo", output_path = td, backend = "R",
                             interactive = FALSE, verbose = FALSE,
                             .responder = responder, .ask = function(...) "",
                             .validate = validate_stub)
    expect_equal(res$attempts, 2L)
    expect_true(isTRUE(res$validated))
    expect_equal(vcount, 2L)
})

test_that("validates on attempt 1", {
    td <- file.path(tempdir(), "ai4b_gen_pass1")
    unlink(td, recursive = TRUE)
    responder <- function(messages) list(stop_reason = "end_turn", content = list(
        list(type = "text",
             text = "```cpp\n// path: Bar.cpp\n#include <x>\nclass Bar{};\n```")))
    res <- ai4bayescode_generate("Model with parameter mu.",
                             classname = "Bar", output_path = td, backend = "R",
                             interactive = FALSE, verbose = FALSE,
                             .responder = responder, .ask = function(...) "",
                             .validate = function(...) list(ok = TRUE))
    expect_equal(res$attempts, 1L)
    expect_true(res$validated)
})

test_that("run_*.R is the runner; the usage example is requested after the PASS", {
    p <- .ai4b_prompt("Poisson GLM", backend = "R", classname = "PG")
    expect_match(p$user, "run_PG.R", fixed = TRUE)
    expect_match(p$user, "max rank-R-hat < 1.05", fixed = TRUE)
    expect_false(grepl("1.01", p$user, fixed = TRUE))

    td <- file.path(tempdir(), "ai4b_gen_example"); unlink(td, recursive = TRUE)
    tn <- 0L; last_user <- character(0)
    responder <- function(messages) {
        tn <<- tn + 1L
        last_user <<- c(last_user, messages[[length(messages)]]$content)
        txt <- if (tn == 1L) paste0(
            "```cpp\n// path: X.cpp\n#include <x>\nclass X{}; // attempt 1\n```\n",
            "```r\n// path: example_X.R\ncat('before PASS')\n```\n",
            "```r\n// path: run_X.R\ncat('AI4BAYES_VALIDATE: PASS\\n')\n```")
        else paste0(
            "```r\n// path: example_X.R\ncat('after PASS')\n```\n",
            "```cpp\n// path: X.cpp\nclass X{}; // not written\n```")
        list(stop_reason = "end_turn", content = list(list(type = "text", text = txt)))
    }
    at_validate <- NULL
    validate <- function(cpp_path, runner_path, classname, verbose) {
        at_validate <<- list(runner = basename(runner_path),
                             example = file.exists(file.path(td, "example_X.R")))
        list(ok = TRUE)
    }
    res <- ai4bayescode_generate("Model with parameter mu.", classname = "X",
                                 output_path = td, backend = "R", interactive = FALSE,
                                 verbose = FALSE, .responder = responder,
                                 .ask = function(...) "", .validate = validate)
    expect_true(res$validated)
    expect_identical(at_validate$runner, "run_X.R")   # run_*, never example_*
    expect_false(at_validate$example)                 # no example file before the PASS
    expect_equal(tn, 2L)                              # code, then the usage-example request
    expect_match(last_user[2], "Validation PASSED", fixed = TRUE)
    expect_identical(readLines(file.path(td, "example_X.R")), "cat('after PASS')")
    expect_true(any(grepl("attempt 1", readLines(file.path(td, "X.cpp")), fixed = TRUE)))
    expect_true(file.path(td, "example_X.R") %in% res$files)
})

test_that("unimplemented provider errors clearly", {
    # gpt-5.5 (openai) now works, so use a still-unimplemented provider (google).
    expect_error(
        ai4bayescode_generate("X", classname = "X", LLM = "gemini-2.5-pro", interactive = FALSE,
                          .responder = function(m) NULL, .ask = function(...) ""),
        regexp = "not yet implemented")
})

test_that("openai (gpt-5.5) is dispatched, no longer errors", {
    td <- file.path(tempdir(), "ai4b_gen_openai"); unlink(td, recursive = TRUE)
    # .responder overrides the transport, so NO live OpenAI call is made.
    responder <- function(messages) list(stop_reason = "end_turn", content = list(
        list(type = "text",
             text = "```cpp\n// path: LR.cpp\n#include <RcppArmadillo.h>\nclass LR{};\n```")))
    res <- ai4bayescode_generate("Linear regression.", classname = "LR", LLM = "gpt-5.5",
                             API_key = "sk-test", effort = "high", backend = "R",
                             output_path = td, interactive = FALSE, verbose = FALSE,
                             .responder = responder,
                             .validate = function(...) list(ok = TRUE))
    expect_true(res$called_api)
    expect_match(res$cpp_path, "LR\\.cpp$")
    expect_true(file.exists(res$cpp_path))
})

test_that("openai converters round-trip", {
    # ---- to_openai: Anthropic assistant-tool_use + a tool_result ----
    msgs <- list(
        list(role = "user", content = "Describe the model."),
        list(role = "assistant", content = list(
            list(type = "text", text = "Eliciting."),
            list(type = "tool_use", id = "call_1", name = "ask_user",
                 input = list(question = "Prior for beta?",
                              options = list("non-informative", "weakly"))))),
        list(role = "user", content = list(
            list(type = "tool_result", tool_use_id = "call_1",
                 content = "non-informative"))))
    oa <- AI4BayesCode:::.ai4b_to_openai_msgs(msgs, "SYSTEM PROMPT")
    expect_identical(oa[[1]]$role, "system")
    expect_identical(oa[[1]]$content, "SYSTEM PROMPT")
    expect_identical(oa[[2]]$role, "user")
    # assistant turn -> tool_calls
    asst <- oa[[3]]
    expect_identical(asst$role, "assistant")
    expect_equal(length(asst$tool_calls), 1L)
    expect_identical(asst$tool_calls[[1]]$id, "call_1")
    expect_identical(asst$tool_calls[[1]]$type, "function")
    expect_identical(asst$tool_calls[[1]][["function"]]$name, "ask_user")
    expect_match(as.character(asst$tool_calls[[1]][["function"]]$arguments), "Prior for beta")
    # tool_result -> role:"tool"
    toolmsg <- oa[[4]]
    expect_identical(toolmsg$role, "tool")
    expect_identical(toolmsg$tool_call_id, "call_1")
    expect_identical(toolmsg$content, "non-informative")

    # ---- from_openai: a tool_calls message -> Anthropic tool_use block ----
    resp_tu <- list(choices = list(list(message = list(
        content = "Let me ask.",
        tool_calls = list(list(id = "call_9", type = "function",
            `function` = list(name = "ask_user",
                arguments = "{\"question\":\"Prior for sigma?\"}")))))))
    a <- AI4BayesCode:::.ai4b_from_openai_response(resp_tu)
    expect_identical(a$stop_reason, "tool_use")
    types <- vapply(a$content, function(b) b$type, "")
    expect_true("text" %in% types)
    tub <- a$content[[which(types == "tool_use")]]
    expect_identical(tub$type, "tool_use")
    expect_identical(tub$id, "call_9")
    expect_identical(tub$name, "ask_user")
    expect_identical(tub$input$question, "Prior for sigma?")

    # ---- from_openai: a plain text message -> text block + end_turn ----
    resp_txt <- list(choices = list(list(message = list(
        content = "```cpp\n// path: Z.cpp\nclass Z{};\n```", tool_calls = NULL))))
    b <- AI4BayesCode:::.ai4b_from_openai_response(resp_txt)
    expect_identical(b$stop_reason, "end_turn")
    expect_equal(length(b$content), 1L)
    expect_identical(b$content[[1]]$type, "text")
    expect_match(b$content[[1]]$text, "path: Z.cpp")
})

test_that("non-interactive missing model_description errors", {
    expect_error(
        ai4bayescode_generate(interactive = FALSE, API_key = ""),
        regexp = "model_description.*required")
})

test_that("default LLM is NULL (asked interactively; resolves to opus non-interactively)", {
    expect_null(formals(ai4bayescode_generate)$LLM)                       # ask-if-missing
    expect_error(AI4BayesCode:::.ai4b_resolve_llm("claude-opus-4-8"), NA)  # bare id resolves OK
})

test_that("effort levels are per-model", {
    expect_true("effort_levels" %in% names(ai4bayescode_models()))
    expect_true("max" %in% AI4BayesCode:::.ai4b_model_effort_levels("claude-opus-4-8"))
    expect_false("xhigh" %in% AI4BayesCode:::.ai4b_model_effort_levels("claude-sonnet-4-6"))
    expect_identical(AI4BayesCode:::.ai4b_model_effort_levels("claude-haiku-4-5"), character(0))
    expect_null(AI4BayesCode:::.ai4b_model_effort_levels("totally-unknown-model"))
})

test_that("interactive: effort re-offered from the model's levels (LLM passed -> model menu skipped)", {
    asked <- character(0); eff_opts <- NULL
    ask <- function(prompt, options = NULL, default = NULL) {
        asked <<- c(asked, prompt)
        if (grepl("effort", prompt, ignore.case = TRUE)) { eff_opts <<- options; return("high") }
        if (grepl("LLM model", prompt)) return(default)           # accept default model (sonnet)
        if (!is.null(default)) return(default)
        "high"
    }
    responder <- function(messages) list(stop_reason = "end_turn", content = list(
        list(type = "text", text = "```cpp\n// path: E.cpp\n#include <x>\nclass E{};\n```")))
    td <- file.path(tempdir(), "ai4b_eff"); unlink(td, recursive = TRUE)
    res <- ai4bayescode_generate("Model with sigma.", classname = "E", LLM = "claude-sonnet-4-6",
                             effort = "xhigh", output_path = td, backend = "R",
                             interactive = TRUE, verbose = FALSE,
                             .responder = responder, .ask = ask,
                             .validate = function(...) list(ok = TRUE))
    expect_false(any(grepl("LLM model", asked)))                  # LLM passed -> model menu SKIPPED
    expect_true(any(grepl("effort", asked, ignore.case = TRUE)))  # effort re-asked (xhigh invalid for sonnet)
    expect_false("xhigh" %in% eff_opts)                           # sonnet's levels exclude xhigh
    expect_true("high" %in% eff_opts)
    expect_true(res$called_api)
})

test_that("interactive: max_attempts menu returns a STRING but is coerced (no sprintf %d error)", {
    # Regression: the "Max generate->validate attempts?" menu returns a STRING ("5"),
    # which is used in sprintf("%d", max_attempts) at prompt-build time. It must be
    # coerced to an integer BEFORE the prompt is built, else:
    #   Error ... invalid format '%d'; use format %s for character objects
    ask <- function(prompt, options = NULL, default = NULL) {
        if (grepl("^Max", prompt))                                 return("5")   # the trigger
        if (grepl("LLM model", prompt))                            return("claude-opus-4-8")
        if (grepl("effort|Thinking", prompt, ignore.case = TRUE))  return("high")
        if (grepl("^Backend", prompt))                             return("both")
        if (!is.null(default)) return(default)
        if (!is.null(options)) return(options[[1]])
        ""
    }
    responder <- function(messages) list(stop_reason = "end_turn", content = list(
        list(type = "text", text = "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{};\n```")))
    td <- file.path(tempdir(), "ai4b_maxatt"); unlink(td, recursive = TRUE)
    expect_error(
        res <- ai4bayescode_generate("linear regression y ~ N(Xb, s^2)", classname = "LR",
                                 output_path = td, interactive = TRUE, verbose = FALSE,
                                 .responder = responder, .ask = ask,
                                 .validate = function(...) list(ok = TRUE)),
        NA)                                       # no error -> the coercion worked
    expect_true(res$called_api)                   # got past prompt-build to the API call
})

test_that("ai4bayescode_generate result prints compactly (transcript / prompt not dumped)", {
    res <- structure(list(
        files      = c("generated/LR.cpp", "generated/run_LR.R"),
        prompt     = list(system = strrep("S", 30000)),
        transcript = strrep("Z", 40000),
        called_api = TRUE, validated = TRUE, attempts = 1L,
        validation = list(stage = "converged")),
        class = c("ai4bayescode_generate", "list"))
    out <- paste(utils::capture.output(print(res)), collapse = "\n")
    expect_lt(nchar(out), 600)                                # compact, not the ~70k dump
    expect_match(out, "validated")
    expect_match(out, "generated/LR.cpp", fixed = TRUE)
    expect_false(grepl(strrep("Z", 200), out, fixed = TRUE)) # transcript NOT dumped
    expect_identical(res$transcript, strrep("Z", 40000))     # ...still accessible by name
})

test_that("auth: OAuth subscription token -> Bearer; API key -> x-api-key", {
    h_oauth <- AI4BayesCode:::.ai4b_anthropic_headers("sk-ant-oat01-abc")
    expect_true(grepl("^Bearer ", h_oauth[["Authorization"]]))
    expect_identical(unname(h_oauth[["anthropic-beta"]]), "oauth-2025-04-20")
    h_api <- AI4BayesCode:::.ai4b_anthropic_headers("sk-ant-api03-xyz")
    expect_identical(unname(h_api[["x-api-key"]]), "sk-ant-api03-xyz")
    expect_true(is.na(h_api["Authorization"]))
})

test_that("provider key falls back to ANTHROPIC_AUTH_TOKEN", {
    old_api <- Sys.getenv("ANTHROPIC_API_KEY", unset = NA)
    old_tok <- Sys.getenv("ANTHROPIC_AUTH_TOKEN", unset = NA)
    on.exit({
        if (is.na(old_api)) Sys.unsetenv("ANTHROPIC_API_KEY") else Sys.setenv(ANTHROPIC_API_KEY = old_api)
        if (is.na(old_tok)) Sys.unsetenv("ANTHROPIC_AUTH_TOKEN") else Sys.setenv(ANTHROPIC_AUTH_TOKEN = old_tok)
    }, add = TRUE)
    Sys.setenv(ANTHROPIC_API_KEY = "", ANTHROPIC_AUTH_TOKEN = "sk-ant-oat01-zzz")
    expect_identical(AI4BayesCode:::.ai4b_provider_key("anthropic"), "sk-ant-oat01-zzz")
})

test_that("effort invalid for the model errors non-interactively", {
    expect_error(
        ai4bayescode_generate("X", classname = "X", LLM = "claude-sonnet-4-6", effort = "xhigh",
                          interactive = FALSE, .responder = function(m) NULL),
        regexp = "not valid for")
})

# ---------------------------------------------------------------------------
# ai4bayescode_set_key / key_status (transport choice: test-generate-cli.R)
# ---------------------------------------------------------------------------
test_that("ai4bayescode_set_key sets the session env var; never prints the full key", {
    old <- Sys.getenv("OPENAI_API_KEY", unset = NA)
    on.exit(if (is.na(old)) Sys.unsetenv("OPENAI_API_KEY") else Sys.setenv(OPENAI_API_KEY = old))
    # Use testthat::capture_messages (a condition handler), NOT
    # capture.output(type="message"): under devtools::test the progress reporter
    # muffles messages at the condition level before they reach the message
    # connection, so capture.output(type="message") returns character(0) and the
    # masked-prefix check below silently fails. capture_messages() is reporter-safe.
    msg <- testthat::capture_messages(ai4bayescode_set_key("sk-proj-abcdef123456789", "openai"))
    expect_identical(Sys.getenv("OPENAI_API_KEY"), "sk-proj-abcdef123456789")
    expect_identical(AI4BayesCode:::.ai4b_provider_key("openai"), "sk-proj-abcdef123456789")
    expect_false(any(grepl("abcdef123456789", msg)))   # full key NOT echoed in the message
    expect_true(any(grepl("sk-pro", msg)))             # masked prefix shown
})

test_that("ai4bayescode_set_key validates the provider and the key", {
    expect_error(ai4bayescode_set_key("", "openai"), "non-empty")
    expect_error(ai4bayescode_set_key("sk-x", "nope"), "should be one of|arg")
})

test_that("ai4bayescode_key_status masks keys and returns a presence vector", {
    old <- Sys.getenv("ANTHROPIC_API_KEY", unset = NA)
    on.exit(if (is.na(old)) Sys.unsetenv("ANTHROPIC_API_KEY") else Sys.setenv(ANTHROPIC_API_KEY = old))
    Sys.setenv(ANTHROPIC_API_KEY = "sk-ant-api-XYZ987654321")
    st  <- suppressMessages(ai4bayescode_key_status())
    expect_true(st[["anthropic"]])
    msg <- testthat::capture_messages(suppressWarnings(ai4bayescode_key_status()))  # reporter-safe (see above)
    expect_true(any(grepl("sk-ant", msg)))             # masked prefix IS shown (was vacuous before)
    expect_false(any(grepl("XYZ987654321", msg)))      # full key NOT echoed
})

# ---------------------------------------------------------------------------
# "stuck after prior" bug: model emits NO code block -> must detect + recover
# ---------------------------------------------------------------------------
test_that("repair message for a no-code attempt forcefully demands the code", {
    m <- AI4BayesCode:::.ai4b_repair_msg(list(stage = "no_code", detail = "no block."))
    expect_match(m, "No sampler code was emitted")
    expect_match(m, "ONLY the fenced code")
    expect_match(m, "// path:")
})

test_that("0-file attempt is detected as no_code, repaired, and the loop recovers", {
    turn_n <- 0L
    responder <- function(messages) {
        turn_n <<- turn_n + 1L
        if (turn_n == 1L)                       # model asks for a prior
            return(list(stop_reason = "tool_use", content = list(
                list(type = "text", text = "Eliciting."),
                list(type = "tool_use", id = "t1", name = "ask_user",
                     input = list(question = "Prior for sigma?",
                                  options = c("Jeffreys", "Half-Normal"))))))
        if (turn_n == 2L)                       # BUG: defers, emits NO code block
            return(list(stop_reason = "end_turn", content = list(
                list(type = "text", text = "Great, I'll generate the sampler now."))))
        list(stop_reason = "end_turn", content = list(list(type = "text",   # then emits code
            text = "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{};\n```")))
    }
    val_cpp <- list()
    validate <- function(cpp_path, runner_path, classname, verbose) {
        val_cpp[[length(val_cpp) + 1L]] <<- cpp_path
        if (is.na(cpp_path)) list(ok = FALSE, stage = "compile", detail = "x") else list(ok = TRUE)
    }
    td <- file.path(tempdir(), "ai4b_nocode"); unlink(td, recursive = TRUE)
    res <- ai4bayescode_generate("Linear regression.", classname = "LR", API_key = "sk-x",
                             output_path = td, backend = "R", interactive = FALSE, verbose = FALSE,
                             max_attempts = 1L, .responder = responder,   # only ONE validation attempt
                             .ask = function(q, options = NULL, default = NULL) "Jeffreys",
                             .validate = validate)
    expect_true(res$validated)                  # recovered even with max_attempts = 1 ...
    expect_identical(res$attempts, 1L)          # ... because the 0-file reply was a FREE retry
    expect_length(val_cpp, 1L)                  # validate ran only for the real code attempt
    expect_match(val_cpp[[1]], "LR\\.cpp$")
})

test_that("truncated reply (stop_reason=max_tokens) is flagged as truncated no_code", {
    responder <- function(messages)             # opens a fence, never closes it
        list(stop_reason = "max_tokens", content = list(list(type = "text",
            text = "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{ // ...cut off")))
    validate <- function(...) stop("validate must not run when 0 files were written")
    td <- file.path(tempdir(), "ai4b_trunc"); unlink(td, recursive = TRUE)
    res <- ai4bayescode_generate("Linear regression.", classname = "LR", API_key = "sk-x",
                             output_path = td, backend = "R", interactive = FALSE, verbose = FALSE,
                             max_attempts = 1L, .responder = responder, .validate = validate)
    expect_false(res$validated)
    expect_identical(res$validation$stage, "no_code")
    expect_match(res$validation$detail, "TRUNCATED")
})

# ---------------------------------------------------------------------------
# confirm_model: state the model + get user approval BEFORE writing code
# ---------------------------------------------------------------------------
test_that("confirm_model toggles a pre-code confirmation step in the prompt", {
    p_yes <- .ai4b_prompt("Linear regression.", confirm_model = TRUE)
    expect_match(p_yes$user, "MODEL CONFIRMATION")
    expect_match(p_yes$user, "ask_user")
    expect_match(p_yes$user, "display-math")            # REQUIRED: full LaTeX formulas
    expect_match(p_yes$user, "parameter summary table") # REQUIRED: parameter table
    p_no <- .ai4b_prompt("Linear regression.", confirm_model = FALSE)
    expect_match(p_no$user, "SKIP the model-confirmation")
})

test_that("generate(): confirm_model follows `interactive`, and can be forced on", {
    resp <- function(m) list(stop_reason = "end_turn", content = list(list(type = "text",
        text = "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{};\n```")))
    ok <- function(...) list(ok = TRUE)
    td <- file.path(tempdir(), "ai4b_confirm"); unlink(td, recursive = TRUE)
    r1 <- ai4bayescode_generate("LR.", classname = "LR", API_key = "sk-x", output_path = td,
                            backend = "R", interactive = FALSE, verbose = FALSE,
                            .responder = resp, .validate = ok)
    expect_match(r1$prompt$user, "SKIP the model-confirmation")   # non-interactive -> no confirm
    r2 <- ai4bayescode_generate("LR.", classname = "LR", API_key = "sk-x", output_path = td,
                            backend = "R", interactive = FALSE, confirm_model = TRUE, verbose = FALSE,
                            .responder = resp, .validate = ok)
    expect_match(r2$prompt$user, "MODEL CONFIRMATION")   # forced on
})

test_that("confirm_model: model confirms via ask_user, then emits code", {
    tn <- 0L
    resp <- function(m) { tn <<- tn + 1L
        if (tn == 1L) return(list(stop_reason = "tool_use", content = list(
            list(type = "text", text = "Here is my understanding."),
            list(type = "tool_use", id = "c1", name = "ask_user",
                 input = list(question = "Model: y~N(Xb,s2), beta flat, sigma Jeffreys. Correct?",
                              options = c("Correct -- generate", "Not quite"))))))
        list(stop_reason = "end_turn", content = list(list(type = "text",
            text = "```cpp\n// path: LR.cpp\n#include <x>\nclass LR{};\n```")))
    }
    asked <- character(0)
    ask <- function(q, options = NULL, default = NULL) { asked <<- c(asked, q); "Correct -- generate" }
    td <- file.path(tempdir(), "ai4b_confirm2"); unlink(td, recursive = TRUE)
    res <- ai4bayescode_generate("LR.", classname = "LR", API_key = "sk-x", output_path = td,
                             backend = "R", interactive = FALSE, confirm_model = TRUE, verbose = FALSE,
                             max_attempts = 1L, .responder = resp, .ask = ask,
                             .validate = function(...) list(ok = TRUE))
    expect_true(res$validated)
    expect_true(any(grepl("Correct\\?", asked)))   # the confirmation reached the user before code
})

test_that("max_tokens defaults to NULL (no chosen cap; model maximum)", {
    expect_null(formals(ai4bayescode_generate)$max_tokens)
})

# ---------------------------------------------------------------------------
# Streaming transport + verify_stream gate + LaTeX console render (new in 1.0)
# ---------------------------------------------------------------------------
test_that("SSE accumulator builds the same content+stop_reason shape as buffered", {
    evs <- list(
        list(type="content_block_start", index=0, content_block=list(type="thinking", thinking="")),
        list(type="content_block_delta", index=0, delta=list(type="thinking_delta", thinking=strrep("r ",50))),
        list(type="content_block_start", index=1, content_block=list(type="text", text="")),
        list(type="content_block_delta", index=1, delta=list(type="text_delta", text="Hello ")),
        list(type="content_block_delta", index=1, delta=list(type="text_delta", text="world")),
        list(type="content_block_start", index=2, content_block=list(type="tool_use", id="t1", name="ask_user")),
        list(type="content_block_delta", index=2, delta=list(type="input_json_delta", partial_json='{"question":"Prior?"}')),
        list(type="message_delta", delta=list(stop_reason="tool_use")))
    st <- list(blocks=list(), stop_reason=NULL, think_chars=0L, next_dot=0L)
    for (ev in evs) st <- AI4BayesCode:::.ai4b_sse_step(st, ev, progress=FALSE)
    r <- AI4BayesCode:::.ai4b_sse_finalize(st)
    expect_identical(r$stop_reason, "tool_use")
    expect_identical(Filter(function(b) identical(b$type,"text"), r$content)[[1]]$text, "Hello world")
    tu <- Filter(function(b) identical(b$type,"tool_use"), r$content)[[1]]
    expect_identical(tu$name, "ask_user")
    expect_identical(tu$input$question, "Prior?")          # input parsed to a list, NOT a string
})

test_that("a streamed-shaped response drives the agent loop unchanged", {
    tn <- 0L
    responder <- function(messages) { tn <<- tn + 1L
        if (tn == 1L)
            AI4BayesCode:::.ai4b_sse_finalize(list(stop_reason="tool_use", blocks=list(
                list(type="text", text="Eliciting."),
                list(type="tool_use", id="t1", name="ask_user",
                     partial='{"question":"Prior for beta?"}'))))
        else list(stop_reason="end_turn", content=list(list(type="text",
            text="```cpp\n// path: SF.cpp\n#include <x>\nclass SF{};\n```"))) }
    td <- file.path(tempdir(), "ai4b_streamshape"); unlink(td, recursive = TRUE)
    asked <- character(0)
    res <- ai4bayescode_generate("Logistic regression with beta.", classname="SF",
        output_path=td, backend="R", interactive=FALSE, verbose=FALSE, max_attempts=1L,
        .responder=responder, .ask=function(q, ...){ asked <<- c(asked, q); "Jeffreys" },
        .validate=function(...) list(ok=TRUE))
    expect_true(res$validated)
    expect_match(asked[1], "Prior for beta")               # the streamed tool_use question reached the user
})

test_that("verify_stream gate does NOT fire under the injected responder (no API call)", {
    responder <- function(m) list(stop_reason="end_turn", content=list(list(type="text",
        text="```cpp\n// path: VS.cpp\n#include <x>\nclass VS{};\n```")))
    td <- file.path(tempdir(), "ai4b_vs"); unlink(td, recursive = TRUE)
    res <- ai4bayescode_generate("LR.", classname="VS", API_key="sk-ant-api-x",
        output_path=td, backend="R", interactive=FALSE, verbose=FALSE,
        .responder=responder, .validate=function(...) list(ok=TRUE))
    expect_true(res$validated)                              # reached generation; gate skipped (responder set)
    expect_true("verify_stream" %in% names(formals(ai4bayescode_generate)))
})

test_that("set_key(check = FALSE) sets the key with no streaming self-check (no network)", {
    old <- Sys.getenv("ANTHROPIC_API_KEY", unset = NA)
    on.exit(if (is.na(old)) Sys.unsetenv("ANTHROPIC_API_KEY") else Sys.setenv(ANTHROPIC_API_KEY = old))
    expect_no_error(suppressMessages(ai4bayescode_set_key("sk-ant-api-fake-xyz", "anthropic", check = FALSE)))
    expect_identical(Sys.getenv("ANTHROPIC_API_KEY"), "sk-ant-api-fake-xyz")
    expect_true("check" %in% names(formals(ai4bayescode_set_key)))
})

test_that("LaTeX console renderer turns display math into readable Unicode", {
    out <- AI4BayesCode:::.ai4b_latex_to_console(
        "$$\\beta \\sim \\mathcal{N}(0, \\sigma^2), \\quad \\sigma > 0$$")
    expect_match(out, "β"); expect_match(out, "σ"); expect_match(out, "~")
    expect_false(grepl("\\\\beta|\\\\sigma|[$][$]", out))   # no raw LaTeX left
})

# ---------------------------------------------------------------------------
# Prior-specification modes: none (non-informative default) / partial / full,
# a multi-parameter elicitation loop, and a full LaTeX model-spec render.
# ---------------------------------------------------------------------------
test_that("no-prior description -> prompt carries the strict non-informative defaults", {
    p <- .ai4b_prompt("Linear regression y ~ N(X beta, sigma^2).")   # names NO priors
    expect_match(p$user, "NON-INFORMATIVE")
    expect_match(p$user, "flat improper")            # real coefs -> flat improper
    expect_match(p$user, "Jeffreys")                 # positive scale -> 1/sigma
})

test_that("full-prior description -> prompt instructs using the stated priors exactly", {
    p <- .ai4b_prompt(
        "y ~ N(X beta, sigma^2); beta ~ Normal(0,10^2); sigma ~ Half-Normal(0,5).")
    expect_match(p$user, "use it EXACTLY")           # stated priors honored verbatim
})

test_that("partial priors via a named list pin the given prior, non-informative for the rest", {
    p <- .ai4b_prompt("Linear regression y ~ N(X beta, sigma^2).",
                             priors = list(beta = "Normal(0, 10^2)"))
    expect_match(p$user, "use these EXACTLY")
    expect_match(p$user, "beta")
    expect_match(p$user, "Normal\\(0, 10")
    expect_match(p$user, "NON-INFORMATIVE")          # sigma (unlisted) falls back
})

test_that("interactive elicitation threads a multi-parameter ask_user loop", {
    tn <- 0L; asked <- character(0)
    responder <- function(messages) { tn <<- tn + 1L
        if (tn == 1L) list(stop_reason="tool_use", content=list(
            list(type="text", text="Prior 1/2."),
            list(type="tool_use", id="p1", name="ask_user",
                 input=list(question="Prior for beta?", options=list("flat","N(0,5^2)")))))
        else if (tn == 2L) list(stop_reason="tool_use", content=list(
            list(type="tool_use", id="p2", name="ask_user",
                 input=list(question="Prior for sigma?", options=list("Jeffreys","HalfN(0,5)")))))
        else list(stop_reason="end_turn", content=list(list(type="text",
            text="```cpp\n// path: Multi.cpp\n#include <x>\nclass Multi{};\n```"))) }
    ask <- function(q, options=NULL, default=NULL) { asked <<- c(asked, q)
        if (grepl("beta", q)) "N(0,5^2)" else "Jeffreys" }
    td <- file.path(tempdir(), "ai4b_multi"); unlink(td, recursive = TRUE)
    res <- ai4bayescode_generate("Linear regression.", classname="Multi", priors="interactive",
        output_path=td, backend="R", interactive=FALSE, verbose=FALSE, max_attempts=1L,
        .responder=responder, .ask=ask, .validate=function(...) list(ok=TRUE))
    expect_true(res$validated)
    expect_length(asked, 2L)
    expect_match(asked[1], "beta"); expect_match(asked[2], "sigma")
    expect_equal(tn, 4L)                             # ask, ask, code, then the usage-example request
})

test_that("confirm_model: a full likelihood+priors LaTeX spec renders to console Unicode", {
    spec <- paste0("$$\\begin{aligned}\n",
        "y_i \\mid \\beta, \\sigma^2 &\\sim \\mathcal{N}(x_i^\\top\\beta,\\ \\sigma^2)\\\\\n",
        "\\beta_j &\\sim \\mathcal{N}(0, 10^2)\\\\\n",
        "\\sigma &\\sim \\mathrm{Half\\text{-}Normal}(0, 5)\n\\end{aligned}$$")
    out <- AI4BayesCode:::.ai4b_latex_to_console(spec)
    expect_match(out, "β"); expect_match(out, "σ"); expect_match(out, "~")
    expect_false(grepl("\\\\beta|\\\\sigma|\\\\mathcal|\\\\begin|\\\\sim|[$][$]", out))
})

# ---------------------------------------------------------------------------
# Streaming MUST preserve the thinking-block signature + redacted_thinking, or
# the FOLLOW-UP turn after an ask_user tool_use is rejected (HTTP 400) by the
# Anthropic API whenever thinking is on (the default effort = "high").
# Regression guard for the confirm_model / interactive-elicitation crash.
# ---------------------------------------------------------------------------
test_that("streaming preserves the thinking signature for multi-turn tool use", {
    evs <- list(
        list(type="content_block_start", index=0, content_block=list(type="thinking", thinking="")),
        list(type="content_block_delta", index=0, delta=list(type="thinking_delta", thinking="reason ")),
        list(type="content_block_delta", index=0, delta=list(type="signature_delta", signature="SIG-xyz")),
        list(type="content_block_start", index=1, content_block=list(type="tool_use", id="t1", name="ask_user")),
        list(type="content_block_delta", index=1, delta=list(type="input_json_delta", partial_json='{"question":"Correct?"}')),
        list(type="message_delta", delta=list(stop_reason="tool_use")))
    st <- list(blocks=list(), stop_reason=NULL, think_chars=0L, next_dot=0L)
    for (ev in evs) st <- AI4BayesCode:::.ai4b_sse_step(st, ev, progress=FALSE)
    r <- AI4BayesCode:::.ai4b_sse_finalize(st)
    expect_identical(r$content[[1]]$type, "thinking")        # thinking-first ordering
    expect_identical(r$content[[1]]$signature, "SIG-xyz")    # signature carried through
    expect_identical(Filter(function(b) identical(b$type,"tool_use"), r$content)[[1]]$name, "ask_user")
})

test_that("streaming preserves a redacted_thinking block with its data payload", {
    evs <- list(
        list(type="content_block_start", index=0, content_block=list(type="redacted_thinking", data="ENC")),
        list(type="content_block_start", index=1, content_block=list(type="text", text="")),
        list(type="content_block_delta", index=1, delta=list(type="text_delta", text="hi")),
        list(type="message_delta", delta=list(stop_reason="end_turn")))
    st <- list(blocks=list(), stop_reason=NULL, think_chars=0L, next_dot=0L)
    for (ev in evs) st <- AI4BayesCode:::.ai4b_sse_step(st, ev, progress=FALSE)
    r <- AI4BayesCode:::.ai4b_sse_finalize(st)
    rt <- Filter(function(b) identical(b$type,"redacted_thinking"), r$content)
    expect_length(rt, 1L)
    expect_identical(rt[[1]]$data, "ENC")
})

test_that("a class name the user set is fixed in the prompt; a derived one may be replaced", {
    p_fixed <- .ai4b_prompt("Poisson GLM", backend = "R", classname = "MyModel")
    expect_match(p_fixed$user, "Use EXACTLY this", fixed = TRUE)
    expect_false(grepl("REPLACE it", p_fixed$user, fixed = TRUE))
    expect_match(.ai4b_prompt("Poisson GLM", backend = "R")$user, "REPLACE it", fixed = TRUE)
    expect_match(.ai4b_prompt("Poisson GLM", backend = "R", classname = "PoissonGlm",
                              classname_fixed = FALSE)$user, "REPLACE it", fixed = TRUE)
})

test_that("a renamed class is sent back for repair before validation", {
    td <- file.path(tempdir(), "ai4b_gen_classname")
    unlink(td, recursive = TRUE)
    turn <- 0L; msgs2 <- NULL
    responder <- function(messages) {
        turn <<- turn + 1L
        if (turn == 2L) msgs2 <<- messages
        cls <- if (turn == 1L) "BayesianLinearRegression" else "MyModel"
        list(stop_reason = "end_turn", content = list(list(type = "text", text = paste0(
            "```cpp\n// path: ", cls, ".cpp\n#include <RcppArmadillo.h>\nclass ", cls,
            " {};\nRCPP_MODULE(m) { Rcpp::class_<", cls, ">(\"", cls, "\"); }\n```\n",
            "```r\n// path: run_", cls, ".R\ncat('AI4BAYES_VALIDATE: PASS\\n')\n```"))))
    }
    vpaths <- character(0)
    validate_stub <- function(cpp_path, runner_path, classname, verbose = FALSE) {
        vpaths <<- c(vpaths, cpp_path); list(ok = TRUE)
    }
    res <- ai4bayescode_generate("Linear regression.", classname = "MyModel",
                                 output_path = td, backend = "R", interactive = FALSE,
                                 verbose = FALSE, .responder = responder,
                                 .ask = function(...) "", .validate = validate_stub)
    expect_true(res$validated)
    expect_equal(res$attempts, 2L)
    expect_length(vpaths, 1L)                    # the renamed reply was not validated
    expect_match(vpaths, "MyModel\\.cpp$")
    expect_true(any(grepl("Use `MyModel` EXACTLY", unlist(msgs2), fixed = TRUE)))
    expect_false(file.exists(file.path(td, "BayesianLinearRegression.cpp")))
    expect_false(file.exists(file.path(td, "run_BayesianLinearRegression.R")))
    expect_true(file.exists(file.path(td, "MyModel.cpp")))
})

test_that("on PASS with a usage example the validation runners are deleted", {
    td <- file.path(tempdir(), "ai4b_gen_runner_del")
    unlink(td, recursive = TRUE)
    turn <- 0L
    responder <- function(messages) {
        turn <<- turn + 1L
        txt <- if (turn == 1L) paste0(
            "```cpp\n// path: Baz.cpp\n#include <x>\nclass Baz{};\n```\n",
            "```r\n// path: run_Baz.R\ncat('AI4BAYES_VALIDATE: PASS\\n')\n```\n",
            "```python\n# path: run_Baz.py\nprint('AI4BAYES_VALIDATE: PASS')\n```")
        else "```r\n// path: example_Baz.R\nm <- 1\n```"
        list(stop_reason = "end_turn", content = list(list(type = "text", text = txt)))
    }
    res <- ai4bayescode_generate("Model with parameter mu.", classname = "Baz",
                                 output_path = td, backend = "both", interactive = FALSE,
                                 verbose = FALSE, .responder = responder,
                                 .ask = function(...) "",
                                 .validate = function(...) list(ok = TRUE))
    expect_true(res$validated)
    expect_false(file.exists(file.path(td, "run_Baz.R")))
    expect_false(file.exists(file.path(td, "run_Baz.py")))
    expect_true(file.exists(file.path(td, "example_Baz.R")))
    expect_false(any(grepl("run_Baz", res$files)))
})

test_that("with no usage example (validation code shipped) the runner is kept", {
    td <- file.path(tempdir(), "ai4b_gen_runner_keep")
    unlink(td, recursive = TRUE)
    turn <- 0L
    responder <- function(messages) {
        turn <<- turn + 1L
        txt <- if (turn == 1L) paste0(
            "```cpp\n// path: Baz.cpp\n#include <x>\nclass Baz{};\n```\n",
            "```r\n// path: run_Baz.R\ncat('AI4BAYES_VALIDATE: PASS\\n')\n```")
        else "The validation code is shipped, as the user chose."
        list(stop_reason = "end_turn", content = list(list(type = "text", text = txt)))
    }
    res <- ai4bayescode_generate("Model with parameter mu.", classname = "Baz",
                                 output_path = td, backend = "R", interactive = FALSE,
                                 verbose = FALSE, .responder = responder,
                                 .ask = function(...) "",
                                 .validate = function(...) list(ok = TRUE))
    expect_true(res$validated)
    expect_true(file.exists(file.path(td, "run_Baz.R")))
})

test_that("a non-interactive run does not claim interactive prior elicitation", {
    td <- file.path(tempdir(), "ai4b_gen_msg")
    unlink(td, recursive = TRUE)
    responder <- function(messages) list(stop_reason = "end_turn", content = list(
        list(type = "text", text = "```cpp\n// path: Qux.cpp\n#include <x>\nclass Qux{};\n```")))
    msgs <- character(0)
    withCallingHandlers(
        ai4bayescode_generate("Model with parameter mu.", classname = "Qux",
                              output_path = td, backend = "R", interactive = FALSE,
                              verbose = TRUE, API_key = "sk-ant-test",
                              .responder = responder, .ask = function(...) "",
                              .validate = function(...) list(ok = TRUE)),
        message = function(m) {
            msgs <<- c(msgs, conditionMessage(m)); invokeRestart("muffleMessage")
        })
    expect_true(any(grepl("Design questions take the documented defaults (interactive = FALSE)",
                          msgs, fixed = TRUE)))
    expect_false(any(grepl("Priors are elicited interactively", msgs, fixed = TRUE)))
})
