# Work with summary statistics for one trait at a time.
gwas_summary <- function(chromosome, position, p_value, lod = NULL, cutoff = 3) {
  n <- length(p_value)
  stopifnot(n > 0, length(chromosome) == n, length(position) == n,
            is.numeric(chromosome), all(is.finite(chromosome)),
            all(chromosome > 0 & chromosome == floor(chromosome)),
            is.numeric(position), all(is.finite(position)), all(position >= 0),
            is.numeric(p_value), all(is.finite(p_value)),
            all(p_value > 0 & p_value <= 1),
            is.numeric(cutoff), length(cutoff) == 1, is.finite(cutoff))
  if (is.null(lod)) lod <- rep(NA_real_, n)
  stopifnot(is.numeric(lod), length(lod) == n, all(is.na(lod) | is.finite(lod)))

  # Gaps separate observed chromosome spans. No reference lengths are needed.
  group <- factor(chromosome, levels = sort(unique(chromosome)))
  starts <- tapply(position, group, min)
  spans <- tapply(position, group, max) - starts
  gap <- max(1, sum(spans) * 0.01)
  offsets <- c(0, head(cumsum(spans + gap), -1))
  index <- as.integer(group)
  hits <- !is.na(lod) & lod >= cutoff
  scan <- data.frame(chromosome, position, p_value, lod, hits,
                     x = position - starts[index] + offsets[index],
                     score = -log10(p_value), band = factor(index %% 2),
                     row.names = NULL)
  qq <- data.frame(expected = -log10(ppoints(n, a = 0.5)),
                   observed = -log10(sort(p_value)))
  retained <- scan[hits, c("chromosome", "position", "lod"), drop = FALSE]
  list(scan = scan, qq = qq, retained = retained[order(-retained$lod), ],
       centers = offsets + spans * 0.5, labels = levels(group))
}

gwas_plots <- function(summary) {
  # Height encodes the marginal test. Rings indicate the separate LOD criterion.
  manhattan <- ggplot2::ggplot(summary$scan, ggplot2::aes(x, score)) +
    ggplot2::geom_point(ggplot2::aes(colour = band), size = 1, alpha = 0.7) +
    ggplot2::geom_point(data = subset(summary$scan, hits), shape = 1,
                        colour = "#BA481E", size = 3) +
    ggplot2::scale_colour_manual(values = c("#326D89", "#79AEA8"), guide = "none") +
    ggplot2::scale_x_continuous(breaks = summary$centers, labels = summary$labels) +
    ggplot2::labs(x = "Chromosome", y = expression(-log[10](italic(P)))) +
    ggplot2::theme_classic()
  qq <- ggplot2::ggplot(summary$qq, ggplot2::aes(expected, observed)) +
    ggplot2::geom_abline(slope = 1, intercept = 0, colour = "#BA481E") +
    ggplot2::geom_point(size = 1.2, colour = "#326D89") +
    ggplot2::coord_equal() +
    ggplot2::labs(x = "Expected negative log10 P", y = "Observed negative log10 P") +
    ggplot2::theme_classic()
  list(manhattan = manhattan, qq = qq)
}
