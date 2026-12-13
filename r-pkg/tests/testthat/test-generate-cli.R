test_that("a failed `claude -p` call stops ai4bayescode_generate with the CLI message", {
    skip_on_os("windows")
    skip_on_cran()
    d <- tempfile("fakeclaude"); dir.create(d)
    calls <- file.path(d, "calls.txt")
    exe <- file.path(d, "claude")
    writeLines(c("#!/bin/sh", "cat > /dev/null", sprintf("echo x >> '%s'", calls),
                 "echo 'Failed to authenticate: test login expired'", "exit 1"), exe)
    Sys.chmod(exe, "0755")
    old <- Sys.getenv(c("PATH", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"), unset = NA)
    on.exit(for (k in names(old)) {
        if (is.na(old[[k]])) Sys.unsetenv(k) else do.call(Sys.setenv, stats::setNames(list(old[[k]]), k))
    }, add = TRUE)
    Sys.setenv(PATH = paste(d, old[["PATH"]], sep = .Platform$path.sep))
    Sys.unsetenv(c("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))
    expect_error(AI4BayesCode:::.ai4b_claude_p_call("system",
                     list(list(role = "user", content = "hi")), "claude-opus-4-7"),
                 "status 1: Failed to authenticate")
    expect_error(AI4BayesCode:::.ai4b_claude_p_call("system",
                     list(list(role = "user", content = "hi")), "claude-opus-4-7"),
                 "run `claude` and then /login", fixed = TRUE)
    unlink(calls)
    expect_error(ai4bayescode_generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)",
                     classname = "CliErr", LLM = "claude-opus-4-7", backend = "R",
                     output_path = file.path(d, "out"), use_cli = TRUE, interactive = FALSE),
                 "Failed to authenticate")
    expect_identical(length(readLines(calls)), 1L)
})

# A `claude` stub: stores stdin, logs one argument per line per call, runs `body`.
.fake_claude <- function(body) {
    d <- tempfile("fakeclaude"); dir.create(d)
    log <- file.path(d, "args.txt"); stdin <- file.path(d, "stdin.txt")
    exe <- file.path(d, "claude")
    writeLines(c("#!/bin/sh", sprintf("cat > '%s'", stdin),
                 sprintf("for a in \"$@\"; do echo \"$a\"; done >> '%s'", log),
                 sprintf("echo '--END--' >> '%s'", log), body), exe)
    Sys.chmod(exe, "0755")
    list(dir = d, stdin = stdin, calls = function() {
        x <- readLines(log); ends <- which(x == "--END--")
        starts <- c(1L, utils::head(ends, -1L) + 1L)
        Map(function(a, b) x[seq_len(b - a) + a - 1L], starts, ends)
    })
}
.cli_reply <- "printf '```cpp\\n// path: C.cpp\\nclass C{};\\n```\\n'"

test_that("the `claude -p` session reads the package and nothing else", {
    skip_on_os("windows")
    skip_on_cran()
    f <- .fake_claude(.cli_reply)
    old <- Sys.getenv("PATH"); on.exit(Sys.setenv(PATH = old), add = TRUE)
    Sys.setenv(PATH = paste(f$dir, old, sep = .Platform$path.sep))
    r <- AI4BayesCode:::.ai4b_claude_p_call("SYS", list(list(role = "user", content = "hi")),
                                            "claude-opus-4-7", effort = "high", timeout = 60)
    expect_match(r$content[[1]]$text, "class C{};", fixed = TRUE)
    a <- f$calls()[[1]]
    expect_true("--safe-mode" %in% a)
    expect_identical(a[which(a == "--tools") + 1L], "Read,Grep,Glob")
    expect_identical(a[which(a == "--allowedTools") + 1L], "Read,Grep,Glob")
    expect_identical(a[which(a == "--effort") + 1L], "high")
    expect_identical(a[which(a == "--model") + 1L], "claude-opus-4-7")
    root <- AI4BayesCode:::.ai4b_pkg_root()
    expect_identical(a[which(a == "--add-dir")[1] + 1L], root)
    txt <- paste(readLines(f$stdin), collapse = "\n")
    sk <- file.path(root, "skills")
    expect_true(grepl(sk, txt, fixed = TRUE))
    expect_true(file.exists(file.path(sk, "codegen.md")))
    expect_true(regexpr("SYS", txt) < regexpr("CLI TRANSPORT", txt))
    expect_true(regexpr("CLI TRANSPORT", txt) < regexpr("user: hi", txt))
})

test_that("an older `claude` CLI gets the allow / deny-list fallback", {
    skip_on_os("windows")
    skip_on_cran()
    f <- .fake_claude(c(paste('case "$*" in *--safe-mode*) echo "error: unknown option',
                              '--safe-mode" >&2; exit 1;; esac'), .cli_reply))
    old <- Sys.getenv("PATH"); on.exit(Sys.setenv(PATH = old), add = TRUE)
    Sys.setenv(PATH = paste(f$dir, old, sep = .Platform$path.sep))
    r <- AI4BayesCode:::.ai4b_claude_p_call("SYS", list(list(role = "user", content = "hi")),
                                            "claude-opus-4-7")
    expect_match(r$content[[1]]$text, "class C{};", fixed = TRUE)
    cl <- f$calls()
    expect_length(cl, 2L)
    expect_true("--safe-mode" %in% cl[[1]])
    expect_false("--safe-mode" %in% cl[[2]])
    expect_identical(cl[[2]][which(cl[[2]] == "--disallowedTools") + 1L],
                     AI4BayesCode:::.ai4b_cli_deny)
})

test_that("a `claude -p` call past the timeout stops with a clear message", {
    skip_on_os("windows")
    skip_on_cran()
    f <- .fake_claude("exec sleep 5")
    old <- Sys.getenv("PATH"); on.exit(Sys.setenv(PATH = old), add = TRUE)
    Sys.setenv(PATH = paste(f$dir, old, sep = .Platform$path.sep))
    expect_error(AI4BayesCode:::.ai4b_claude_p_call("SYS",
                     list(list(role = "user", content = "hi")), "m", timeout = 1),
                 "did not finish within 1 s")
})

test_that("ai4bayescode_generate passes effort and timeout to the CLI call", {
    skip_on_os("windows")
    skip_on_cran()
    skip_if_not(utils::packageVersion("testthat") >= "3.1.7")
    f <- .fake_claude("exit 0")
    old <- Sys.getenv(c("PATH", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"), unset = NA)
    on.exit(for (k in names(old)) {
        if (is.na(old[[k]])) Sys.unsetenv(k) else do.call(Sys.setenv, stats::setNames(list(old[[k]]), k))
    }, add = TRUE)
    Sys.setenv(PATH = paste(f$dir, old[["PATH"]], sep = .Platform$path.sep))
    Sys.unsetenv(c("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))
    out <- file.path(f$dir, "out")
    seen <- list()
    local_mocked_bindings(.ai4b_claude_p_call = function(system, msgs, model, effort = NULL,
                                                         timeout = 0) {
        seen[[length(seen) + 1L]] <<- list(model = model, effort = effort, timeout = timeout)
        list(stop_reason = "end_turn", content = list(list(type = "text",
             text = sprintf("```cpp\n// path: %s/X.cpp\nint x;\n```", out))))
    }, .package = "AI4BayesCode")
    ai4bayescode_generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname = "X",
                          LLM = "claude-opus-4-7", effort = "high", backend = "R",
                          output_path = out, use_cli = TRUE, interactive = FALSE,
                          verbose = FALSE, max_attempts = 1L,
                          .validate = function(...) list(ok = FALSE, stage = "compile",
                                                         detail = "x"))
    expect_identical(seen, list(list(model = "claude-opus-4-7", effort = "high",
                                     timeout = 1800)))
})

# ---------------------------------------------------------------------------
# Transport: a key -> the API; no key -> the `claude` CLI; neither -> error.
# Both transports are mocked, so no real CLI or API is reached.
# ---------------------------------------------------------------------------
# Unset the provider keys and put `dir` (or nothing) on the PATH; returns a restorer.
.isolate_env <- function(dir = NULL) {
    keys <- c("PATH", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY")
    old <- Sys.getenv(keys, unset = NA)
    Sys.unsetenv(keys[-1L])
    Sys.setenv(PATH = if (is.null(dir)) "" else paste(dir, old[["PATH"]],
                                                       sep = .Platform$path.sep))
    function() for (k in names(old)) {
        if (is.na(old[[k]])) Sys.unsetenv(k)
        else do.call(Sys.setenv, stats::setNames(list(old[[k]]), k))
    }
}

# Mock both transports in the calling test; record the first user message each gets.
.mock_transports <- function(out, cli_ok, api_ok, env = parent.frame()) {
    seen <- new.env()
    seen$cli <- list(); seen$api <- list()
    reply <- list(stop_reason = "end_turn", content = list(list(type = "text",
                  text = sprintf("```cpp\n// path: %s/X.cpp\nint x;\n```", out))))
    local_mocked_bindings(
        .ai4b_claude_p_call = function(system, msgs, model, effort = NULL, timeout = 0) {
            if (!cli_ok) stop("the `claude` CLI must not be used here")
            seen$cli[[length(seen$cli) + 1L]] <- msgs[[1]]$content
            reply
        },
        .ai4b_anthropic_request = function(system, messages, ...) {
            if (!api_ok) stop("the API must not be used here")
            seen$api[[length(seen$api) + 1L]] <- messages[[1]]$content
            reply
        },
        .package = "AI4BayesCode", .env = env)
    seen
}

.fail_validation <- function(...) list(ok = FALSE, stage = "compile", detail = "x")

test_that("with no key, ai4bayescode_generate uses the claude CLI", {
    skip_on_os("windows")
    skip_on_cran()
    skip_if_not(utils::packageVersion("testthat") >= "3.1.7")
    f <- .fake_claude("exit 0")
    restore <- .isolate_env(f$dir); on.exit(restore(), add = TRUE)
    out <- file.path(f$dir, "out")
    seen <- .mock_transports(out, cli_ok = TRUE, api_ok = FALSE)
    msgs <- testthat::capture_messages(
        ai4bayescode_generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname = "X",
                              LLM = "claude-opus-4-7", backend = "R", output_path = out,
                              interactive = FALSE, max_attempts = 1L,
                              .validate = .fail_validation))
    expect_length(seen$cli, 1L)
    expect_true(any(grepl("since no API key is set", msgs, fixed = TRUE)))
})

test_that("with a key, ai4bayescode_generate uses the API even if claude is on the PATH", {
    skip_on_os("windows")
    skip_on_cran()
    skip_if_not(utils::packageVersion("testthat") >= "3.1.7")
    skip_if_not_installed("httr2")
    f <- .fake_claude("exit 0")
    restore <- .isolate_env(f$dir); on.exit(restore(), add = TRUE)
    out <- file.path(f$dir, "out")
    seen <- .mock_transports(out, cli_ok = FALSE, api_ok = TRUE)
    ai4bayescode_generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname = "X",
                          LLM = "claude-opus-4-7", backend = "R", output_path = out,
                          API_key = "sk-ant-api03-test", interactive = FALSE,
                          verbose = FALSE, verify_stream = FALSE, max_attempts = 1L,
                          .validate = .fail_validation)
    expect_length(seen$api, 1L)
})

test_that("use_cli = TRUE without a claude CLI stops with an error", {
    restore <- .isolate_env(NULL); on.exit(restore(), add = TRUE)
    td <- file.path(tempdir(), "ai4b_cli_missing"); unlink(td, recursive = TRUE)
    expect_error(ai4bayescode_generate("Linear regression.", classname = "LR",
                                       API_key = "sk-ant-api03-test", output_path = td,
                                       backend = "R", interactive = FALSE, use_cli = TRUE,
                                       verbose = FALSE),
                 "use_cli = TRUE but the `claude` CLI is not on the PATH")
    expect_false(dir.exists(td))
})

test_that("an OpenAI model with no OpenAI key stops even if claude is on the PATH", {
    skip_on_os("windows")
    f <- .fake_claude("exit 0")
    restore <- .isolate_env(f$dir); on.exit(restore(), add = TRUE)
    expect_error(suppressWarnings(
        ai4bayescode_generate("Linear regression.", classname = "LR", LLM = "gpt-5.5",
                              output_path = file.path(f$dir, "out"), backend = "R",
                              interactive = FALSE, verbose = FALSE)),
        "No OpenAI API key is set")
})

test_that("an interactive CLI run asks no key and sends the non-interactive prompt", {
    skip_on_os("windows")
    skip_on_cran()
    skip_if_not(utils::packageVersion("testthat") >= "3.1.7")
    f <- .fake_claude("exit 0")
    restore <- .isolate_env(f$dir); on.exit(restore(), add = TRUE)
    out <- file.path(f$dir, "out")
    seen <- .mock_transports(out, cli_ok = TRUE, api_ok = FALSE)
    asked <- character(0)
    ai4bayescode_generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname = "X",
                          LLM = "claude-opus-4-7", effort = "high", backend = "R",
                          output_path = out, max_attempts = 1L, interactive = TRUE,
                          verbose = FALSE,
                          .ask = function(prompt, options = NULL, default = NULL) {
                              asked <<- c(asked, prompt)
                              ""
                          },
                          .validate = .fail_validation)
    expect_length(asked, 0L)
    expect_length(seen$cli, 1L)
    user <- seen$cli[[1]]
    expect_true(grepl("Non-interactive: SKIP the model-confirmation pause", user,
                      fixed = TRUE))
    expect_true(grepl("Apply them SILENTLY", user, fixed = TRUE))
    expect_false(grepl("ELICIT", user, fixed = TRUE))
})

test_that("the CLI transport warns when interactive priors are requested", {
    skip_on_os("windows")
    skip_on_cran()
    skip_if_not(utils::packageVersion("testthat") >= "3.1.7")
    f <- .fake_claude("exit 0")
    restore <- .isolate_env(f$dir); on.exit(restore(), add = TRUE)
    out <- file.path(f$dir, "out")
    seen <- .mock_transports(out, cli_ok = TRUE, api_ok = FALSE)
    expect_warning(
        ai4bayescode_generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname = "X",
                              LLM = "claude-opus-4-7", backend = "R", output_path = out,
                              priors = "interactive", confirm_model = TRUE,
                              interactive = FALSE, verbose = FALSE, max_attempts = 1L,
                              .validate = .fail_validation),
        "no ask_user round trip")
    user <- seen$cli[[1]]
    expect_false(grepl("ELICIT", user, fixed = TRUE))
    expect_true(grepl("Non-interactive: SKIP", user, fixed = TRUE))
})
