test_that("a non-interactive generate answers ask_user without reading the console", {
    out <- tempfile("noninteractive")
    n <- 0L
    seen <- NULL
    resp <- function(msgs) {
        n <<- n + 1L
        if (n == 1L)
            return(list(stop_reason = "tool_use", content = list(list(
                type = "tool_use", id = "t1", name = "ask_user",
                input = list(question = "Which sampler?", options = list("NUTS", "Gibbs"))))))
        if (n == 2L) seen <<- msgs[[length(msgs)]]$content[[1]]
        list(stop_reason = "end_turn", content = list(list(type = "text",
             text = sprintf("```cpp\n// path: %s/X.cpp\nint x;\n```", out))))
    }
    ai4bayescode_generate("y ~ Normal(mu, 1); mu ~ Normal(0, 1)", classname = "X",
                          LLM = "claude-opus-4-7", backend = "R", output_path = out,
                          interactive = FALSE, verbose = FALSE, max_attempts = 1L,
                          .responder = resp,
                          .validate = function(...) list(ok = FALSE, stage = "compile",
                                                         detail = "x"))
    expect_identical(seen$tool_use_id, "t1")
    expect_identical(seen$content, AI4BayesCode:::.ai4b_noninteractive_answer)
})
