# ai4bayescode_diagnose(): accepted inputs, checks and label switching.
skip_if_not_installed("posterior")

set.seed(7)
n <- 300

test_that("a 3-D key works with n_burn, and n x 1 keys keep their name", {
  h <- list(mu = matrix(rnorm(n), n, 1), S = array(rnorm(n * 4), c(n, 2, 2)))
  d <- ai4bayescode_diagnose(h, n_burn = 100, plot = FALSE)
  expect_equal(d$summary$variable, c("mu", "S[1]", "S[2]", "S[3]", "S[4]"))
})

test_that("keys with different numbers of draws are an error, not recycled", {
  expect_error(ai4bayescode_diagnose(list(a = rnorm(400), b = rnorm(200)), plot = FALSE),
               "different numbers of draws")
})

test_that("a history whose keys hold no value is a clear error", {
  expect_error(ai4bayescode_diagnose(list(beta = matrix(numeric(0), n, 0)), plot = FALSE),
               "no key holds a value")
  d <- ai4bayescode_diagnose(list(beta = matrix(numeric(0), n, 0), s = rnorm(n)), plot = FALSE)
  expect_equal(d$summary$variable, "s")
})

test_that("a run and a list of histories give the R-hat across chains", {
  h1 <- list(mu = rnorm(n), b = matrix(rnorm(2 * n), n, 2))
  h2 <- list(mu = rnorm(n) + 3, b = matrix(rnorm(2 * n), n, 2))
  d_run  <- ai4bayescode_diagnose(list(histories = list(h1, h2)), plot = FALSE)
  d_list <- ai4bayescode_diagnose(list(h1, h2), plot = FALSE)
  expect_equal(d_run$summary, d_list$summary)
  mu_rhat <- d_run$summary$rhat[d_run$summary$variable == "mu"]
  expect_equal(mu_rhat, posterior::rhat(cbind(h1$mu, h2$mu)))
  expect_gt(mu_rhat, 1.5)                         # the chains disagree
})

test_that("label switching is checked only on the keys named in exchangeable", {
  # Two chains that visit the two orderings of the same two components.
  a <- cbind(rnorm(n, -2, 0.1), rnorm(n, 2, 0.1))
  h1 <- list(mu = a, beta = matrix(rnorm(n), n, 1))
  h2 <- list(mu = a[, 2:1], beta = matrix(rnorm(n), n, 1))
  d0 <- ai4bayescode_diagnose(list(h1, h2), plot = FALSE)
  expect_length(d0$label_switch, 0L)
  expect_message(d1 <- ai4bayescode_diagnose(list(h1, h2), plot = FALSE, exchangeable = "mu"),
                 "label switching in mu")
  expect_named(d1$label_switch, "mu")
  d2 <- ai4bayescode_diagnose(list(h1, h2), plot = FALSE, exchangeable = "mu",
                              order_components = "mu")
  expect_true(all(d2$summary$rhat[startsWith(d2$summary$variable, "mu")] < 1.05))
})

test_that("rhat_summary checks label switching on exchangeable keys only", {
  a <- cbind(rnorm(n, -2, 0.1), rnorm(n, 2, 0.1))
  run <- list(histories = list(list(mu = a), list(mu = a[, 2:1])))
  expect_null(attr(ai4bayescode_rhat_summary(run), "label_switch"))
  s <- suppressMessages(ai4bayescode_rhat_summary(run, exchangeable = "mu"))
  expect_named(attr(s, "label_switch"), "mu")
  s2 <- ai4bayescode_rhat_summary(run, exchangeable = "mu", order_components = "mu")
  expect_lt(s2$mu$max_rhat, 1.05)
})

test_that("the plot shows at most max_plot parameters and pars selects them", {
  skip_if_not_installed("bayesplot")
  h <- list(s = rnorm(n), f = matrix(rnorm(30 * n), n, 30))
  expect_message(d <- ai4bayescode_diagnose(h, max_plot = 4), "plotting 4 of 31")
  expect_false(is.null(d$plot))
  expect_silent(ai4bayescode_diagnose(h, pars = c("s", "f[2]")))
  expect_error(ai4bayescode_diagnose(h, pars = "nope"), "names no parameter")
})
