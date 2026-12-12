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
    unlink(calls)
    expect_error(ai4bayescode_generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)",
                     classname = "CliErr", LLM = "claude-opus-4-7", backend = "R",
                     output_path = file.path(d, "out"), use_cli = TRUE, interactive = FALSE),
                 "Failed to authenticate")
    expect_identical(length(readLines(calls)), 1L)
})
