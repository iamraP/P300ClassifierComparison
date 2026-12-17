library(ggplot2)

paired_pairwise_wilcox_test_to_excel <- function(data, output_file) {

  stopifnot(!anyNA(data$Session), !anyNA(data$Classifier))
  stopifnot(!anyDuplicated(data[c("Session", "Classifier")]))

  groups <- sort(unique(as.character(data$Classifier)))

  results <- lapply(combn(groups, 2, simplify = FALSE), function(g) {

    # Select the two classifiers and match their sessions
    a <- data[data$Classifier == g[1], c("Session", "Accuracy")]
    b <- data[data$Classifier == g[2], c("Session", "Accuracy")]
    paired <- merge(a, b, by = "Session", suffixes = c(".x", ".y"))

    # Remove sessions with a missing accuracy for either classifier
    total <- nrow(paired)
    paired <- na.omit(paired)
    n <- nrow(paired)
    stopifnot(n >= 2)

    # Convert accuracies to correct selections out of 18
    x <- round(18 * paired$Accuracy.x)
    y <- round(18 * paired$Accuracy.y)

    if (all(x == y)) {
      W <- 0
      p <- 1
      r <- 0
    } else {
      test <- wilcox.test(x, y, paired = TRUE, exact = FALSE)
      W <- unname(test$statistic)
      p <- test$p.value

      effect_data <- data.frame(
        Accuracy = c(x, y), Classifier = factor(rep(g, each = n), levels = g)
      )
      r <- rstatix::wilcox_effsize(effect_data, Accuracy ~ Classifier, paired = TRUE)$effsize
    }

    data.frame(
      group1 = g[1], group2 = g[2], n_pairs = n, n_excluded = total - n,
      mean_difference_pp = 100 * mean(paired$Accuracy.x - paired$Accuracy.y),
      W = W, p = p, r = r
    )
  })

  results <- do.call(rbind, results)
  results$p_bonferroni <- p.adjust(results$p, method = "bonferroni")

  path <- file.path("results", paste0("revision_", output_file, "_pairwise.xlsx"))
  openxlsx::write.xlsx(results, path)

  invisible(results)
}

bootstrap_ci <- function(values, montage, block_length, B = 10000) {

  draws <- lapply(split(values, montage), function(v) {
    samples <- boot::tsboot(v, mean, R = B, l = block_length, sim = "fixed")$t[, 1]
    samples * length(v) / length(values)
  })

  unname(quantile(Reduce("+", draws), c(0.025, 0.975)))
}

paired_ci <- function(data) {
  total <- nrow(data)
  data <- data[order(data$Session), ]
  valid <- is.finite(data$Accuracy_reference) & is.finite(data$Accuracy_comparison)
  excluded <- paste(data$Session[!valid], collapse = ", ")
  data <- data[valid, ]
  stopifnot(nrow(data) >= 2)
  data$Difference_pp <- 100 * (data$Accuracy_comparison - data$Accuracy_reference)

  results <- list()
  for (L in 1:4) {
    ci <- if (all(table(data$Montage) >= L)) {
      bootstrap_ci(data$Difference_pp, data$Montage, L)
    } else c(NA_real_, NA_real_)

    results[[L]] <- data.frame(
      n_expected = total, n_sessions = nrow(data), n_excluded = total - nrow(data),
      block_length = L, mean_reference_pct = 100 * mean(data$Accuracy_reference),
      mean_comparison_pct = 100 * mean(data$Accuracy_comparison),
      mean_difference_pp = mean(data$Difference_pp), sd_difference_pp = sd(data$Difference_pp),
      ci_low = ci[1], ci_high = ci[2],
      Sessions = paste(data$Session, collapse = ", "), ExcludedSessions = excluded
    )
  }
  do.call(rbind, results)
}

accuracy_summary <- function(data, confidence_interval = TRUE) {
  total <- nrow(data)
  data <- data[is.finite(data$Accuracy), ]
  data <- data[order(data$Session), ]
  stopifnot(nrow(data) > 0)
  ci <- if (confidence_interval && nrow(data) >= 2) {
    bootstrap_ci(100 * data$Accuracy, data$Montage, 1)
  } else c(NA_real_, NA_real_)

  data.frame(
    n_expected = total, n_sessions = nrow(data), n_missing = total - nrow(data),
    mean_accuracy_pct = 100 * mean(data$Accuracy), sd_accuracy_pp = 100 * sd(data$Accuracy),
    median_accuracy_pct = 100 * median(data$Accuracy),
    min_accuracy_pct = 100 * min(data$Accuracy), max_accuracy_pct = 100 * max(data$Accuracy),
    ci_low_pct = ci[1], ci_high_pct = ci[2], Sessions = paste(data$Session, collapse = ", ")
  )
}

compare_conditions <- function(data, reference_condition, comparison_condition) {
  results <- list()
  pairs <- list()
  for (classifier in sort(unique(data$Classifier), method = "radix")) {
    reference <- subset(data, Condition == reference_condition & Classifier == classifier,
                        select = c(Session, Montage, Accuracy))
    comparison <- subset(data, Condition == comparison_condition & Classifier == classifier,
                         select = c(Session, Montage, Accuracy))
    paired_data <- merge(reference, comparison, by = c("Session", "Montage"),
                         suffixes = c("_reference", "_comparison"), all = TRUE)
    results[[length(results) + 1]] <- data.frame(Classifier = classifier, paired_ci(paired_data))
    pairs[[length(pairs) + 1]] <- data.frame(Classifier = classifier, paired_data)
  }
  list(CI = do.call(rbind, results), Session_pairs = do.call(rbind, pairs))
}

#### Inputs ####
all_acc <- read.csv("results/accuracies_revision_all.csv", stringsAsFactors = FALSE)
all_acc$CalibrationSource <- as.logical(all_acc$CalibrationSource)
stopifnot(!anyNA(all_acc$CalibrationSource))
all_acc <- subset(all_acc, Ep2Avg == 8)

session_info <- read.csv("results/revision_session_info.csv", stringsAsFactors = FALSE)
session_info$Dates <- as.Date(session_info$Dates)
stopifnot(!anyNA(session_info$Dates), !anyDuplicated(session_info$Session), !anyDuplicated(session_info$Dates))

all_acc$Dates <- session_info$Dates[match(all_acc$Session, session_info$Session)]
all_acc$Montage <- session_info$Montage[match(all_acc$Session, session_info$Session)]
stopifnot(!anyNA(all_acc$Dates), !anyDuplicated(all_acc[c("Condition", "Classifier", "Session")]))
later_acc <- subset(all_acc, !CalibrationSource)
selected_classifiers <- c("SWLDA", "FGMDM_xDawn", "TS_LG_xDawn")

timing_files <- sort(list.files(pattern = "^classifier_times_[0-9_]+\\.csv$", full.names = TRUE))
stopifnot(length(timing_files) > 0)
timing_file <- tail(timing_files, 1)
classifier_times <- read.csv(timing_file, stringsAsFactors = FALSE)
classifier_times$FitAttempted <- as.logical(classifier_times$FitAttempted)
stopifnot(!anyNA(classifier_times$FitAttempted), all(is.finite(classifier_times$Time_s)), all(classifier_times$Time_s >= 0))
classifier_times$ConditionRaw <- classifier_times$Condition

online_accuracy <- read.csv("results/online_accuracy.csv", sep = ";", fileEncoding = "UTF-8-BOM")
online_accuracy$Dates <- as.Date(online_accuracy$Datum, "%d.%m.%Y")
online_accuracy$Accuracy <- as.numeric(gsub("%", "", online_accuracy$Online.Accuracy)) / 100

expected_sessions <- c(5, 6, 8, 9, 13, 14, 15, 17, 24:31, 33:49)
common <- subset(later_acc, Session %in% expected_sessions)

#### C01: Three source sessions versus one, with three runs in total ####
set.seed(7)
matched_comparison <- compare_conditions(common, "trans1", "trans3_run1")
matched_results <- matched_comparison$CI
openxlsx::write.xlsx(matched_results, "results/revision_matched_training_CI.xlsx")

#### C02: Nine versus three runs from the same source sessions ####
set.seed(7)
training_volume_data <- subset(common, Condition %in% c("trans3_run1", "trans3"))
stopifnot(length(unique(training_volume_data$Classifier)) == 26,
          all(table(training_volume_data$Classifier, training_volume_data$Condition) == length(expected_sessions)),
          all(is.finite(training_volume_data$Accuracy)))
training_volume_comparison <- compare_conditions(training_volume_data, "trans3_run1", "trans3")
training_volume_results <- training_volume_comparison$CI
openxlsx::write.xlsx(training_volume_comparison, "results/revision_training_volume_CI.xlsx")

set.seed(7)

#### C03: Original online SWLDA versus retrospective Sess3 SWLDA ####
online <- merge(session_info, online_accuracy[c("Dates", "Accuracy")], by = "Dates", all = TRUE)
online <- online[order(online$Session), ]
stopifnot(nrow(online) == nrow(session_info), !anyNA(online$Session), !anyNA(online$Accuracy))

online_checks <- online
online_checks$NearestAccuracyFrom18 <- round(18 * online_checks$Accuracy) / 18
online_checks$CompatibleWithRounded18 <- abs(online_checks$Accuracy - online_checks$NearestAccuracyFrom18) <= 0.005 + 1e-10

reference <- online[c("Session", "Montage", "Accuracy")]
comparison <- subset(later_acc, Condition == "sess3" & Classifier == "SWLDA", select = c(Session, Montage, Accuracy))
baseline_pairs <- merge(reference, comparison, by = c("Session", "Montage"), suffixes = c("_reference", "_comparison"), all = TRUE)
baseline_pairs <- baseline_pairs[order(baseline_pairs$Session), ]
baseline_pairs$Difference_pp <- 100 * (baseline_pairs$Accuracy_comparison - baseline_pairs$Accuracy_reference)

baseline_rows <- list()
for (montage in c("All", "A", "B")) {
  d <- if (montage == "All") baseline_pairs else subset(baseline_pairs, Montage == montage)
  baseline_rows[[length(baseline_rows) + 1]] <- data.frame(
    Montage = montage, paired_ci(d),
    mean_absolute_difference_pp = mean(abs(d$Difference_pp), na.rm = TRUE),
    max_absolute_difference_pp = max(abs(d$Difference_pp), na.rm = TRUE)
  )
}
baseline_results <- do.call(rbind, baseline_rows)

# A missing prediction after an attempted fit is reported as a failed fit, not 0% accuracy.
fit_status <- merge(all_acc, classifier_times[c("ConditionRaw", "Session", "Classifier", "FitAttempted", "Time_s")],
                    by = c("ConditionRaw", "Session", "Classifier"), all = TRUE)
stopifnot(nrow(fit_status) == nrow(all_acc), !anyNA(fit_status$FitAttempted), !anyNA(fit_status$Condition))
fit_status$FitFailed <- fit_status$FitAttempted & !is.finite(fit_status$Accuracy)
fit_status$PredictionMissing <- !is.finite(fit_status$Accuracy)

fit_rows <- lapply(split(fit_status, list(fit_status$Condition, fit_status$Classifier, fit_status$Montage), drop = TRUE), function(d) {
  data.frame(
    Condition = d$Condition[1], Classifier = d$Classifier[1], Montage = d$Montage[1],
    n_sessions = nrow(d), n_fits_attempted = sum(d$FitAttempted), n_failed_fits = sum(d$FitFailed),
    n_missing_predictions = sum(d$PredictionMissing),
    n_valid_zero_accuracies = sum(d$Accuracy == 0, na.rm = TRUE),
    FailedSessions = paste(d$Session[d$FitFailed], collapse = ", ")
  )
})
fit_results <- do.call(rbind, fit_rows)

openxlsx::write.xlsx(list(CI = baseline_results, Session_pairs = baseline_pairs,
                        Online_value_checks = online_checks, Fit_summary = fit_results,
                        Failed_fits = subset(fit_status, FitFailed)),
                     "results/revision_swlda_validation.xlsx")

#### C04: Remaining calibration comparisons ####
sess_comparison <- compare_conditions(later_acc, "sess1", "sess3")
trans_comparison <- compare_conditions(common, "trans1", "trans3")
calibration_results <- rbind(
  data.frame(Comparison = "sess3 - sess1", sess_comparison$CI),
  data.frame(Comparison = "trans3 - trans1", trans_comparison$CI)
)
calibration_pairs <- rbind(
  data.frame(Comparison = "sess3 - sess1", sess_comparison$Session_pairs),
  data.frame(Comparison = "trans3 - trans1", trans_comparison$Session_pairs)
)
openxlsx::write.xlsx(list(CI = calibration_results, Session_pairs = calibration_pairs),
                     "results/revision_calibration_comparisons.xlsx")

#### C05: Accuracy summaries and classifier tests ####
condition_names <- c(sess3 = "Sess3", sess1 = "Sess1", trans1 = "Trans1",
                     trans3 = "Trans3", trans3_run1 = "Trans3_run1")
accuracy_rows <- list()
for (condition in unique(later_acc$Condition)) {
  condition_data <- subset(later_acc, Condition == condition)
  paired_pairwise_wilcox_test_to_excel(condition_data, condition_names[[condition]])

  for (classifier in sort(unique(later_acc$Classifier), method = "radix")) {
    for (montage in c("All", "A", "B")) {
      d <- subset(condition_data, Classifier == classifier)
      if (montage != "All") d <- subset(d, Montage == montage)
      accuracy_rows[[length(accuracy_rows) + 1]] <- data.frame(
        Condition = condition, Classifier = classifier, Montage = montage, accuracy_summary(d)
      )
    }
  }
}
accuracy_results <- do.call(rbind, accuracy_rows)

friedman_rows <- lapply(unique(later_acc$Condition), function(condition) {
  d <- subset(later_acc, Condition == condition)
  complete <- tapply(is.finite(d$Accuracy), d$Session, all)
  test <- friedman.test(Accuracy ~ Classifier | Session, data = d, na.action = na.pass)
  data.frame(Condition = condition, n_complete = sum(complete), n_excluded = sum(!complete),
             chi_squared = unname(test$statistic), df = unname(test$parameter), p = test$p.value,
             Sessions = paste(names(complete)[complete], collapse = ", "),
             ExcludedSessions = paste(names(complete)[!complete], collapse = ", "))
})
friedman_results <- do.call(rbind, friedman_rows)
openxlsx::write.xlsx(list(Summary = accuracy_results, Friedman = friedman_results),
                     "results/revision_accuracy_summary.xlsx")

#### C06: Calibration-source results for the supplement ####
source_acc <- subset(all_acc, CalibrationSource)
source_rows <- list()
for (condition in unique(source_acc$Condition)) {
  for (classifier in sort(unique(source_acc$Classifier), method = "radix")) {
    for (montage in c("All", "A", "B")) {
      d <- subset(source_acc, Condition == condition & Classifier == classifier)
      if (montage != "All") d <- subset(d, Montage == montage)
      source_rows[[length(source_rows) + 1]] <- data.frame(
        Condition = condition, Classifier = classifier, Montage = montage,
        accuracy_summary(d, confidence_interval = FALSE)
      )
    }
  }
}
source_results <- do.call(rbind, source_rows)
openxlsx::write.xlsx(list(Summary = source_results, Session_values = source_acc),
                     "results/revision_calibration_sources.xlsx")

#### C07: Classifier improvements over SWLDA ####
improvement_rows <- list()
improvement_pairs <- list()
for (condition in unique(later_acc$Condition)) {
  reference <- subset(later_acc, Condition == condition & Classifier == "SWLDA", select = c(Session, Montage, Accuracy))

  for (classifier in sort(setdiff(unique(later_acc$Classifier), "SWLDA"), method = "radix")) {
    comparison <- subset(later_acc, Condition == condition & Classifier == classifier, select = c(Session, Montage, Accuracy))
    paired_data <- merge(reference, comparison, by = c("Session", "Montage"), suffixes = c("_reference", "_comparison"), all = TRUE)
    improvement_rows[[length(improvement_rows) + 1]] <- data.frame(Condition = condition, Classifier = classifier, Reference = "SWLDA", paired_ci(paired_data))
    improvement_pairs[[length(improvement_pairs) + 1]] <- data.frame(Condition = condition, Classifier = classifier, paired_data)
  }
}
improvement_results <- do.call(rbind, improvement_rows)
openxlsx::write.xlsx(list(CI = improvement_results, Session_pairs = do.call(rbind, improvement_pairs)),
                     "results/revision_classifier_improvements.xlsx")

#### C08: Effects of xDawn ####
xdawn_rows <- list()
xdawn_pairs <- list()
xdawn_classifiers <- sort(grep("_xDawn$", unique(later_acc$Classifier), value = TRUE), method = "radix")

for (condition in unique(later_acc$Condition)) {
  for (classifier in xdawn_classifiers) {
    without_xdawn <- sub("_xDawn$", "", classifier)
    reference <- subset(later_acc, Condition == condition & Classifier == without_xdawn, select = c(Session, Montage, Accuracy))
    comparison <- subset(later_acc, Condition == condition & Classifier == classifier, select = c(Session, Montage, Accuracy))
    paired_data <- merge(reference, comparison, by = c("Session", "Montage"), suffixes = c("_reference", "_comparison"), all = TRUE)
    xdawn_rows[[length(xdawn_rows) + 1]] <- data.frame(Condition = condition, Classifier = classifier, Reference = without_xdawn, paired_ci(paired_data))
    xdawn_pairs[[length(xdawn_pairs) + 1]] <- data.frame(Condition = condition, Classifier = classifier, Reference = without_xdawn, paired_data)
  }
}
xdawn_results <- do.call(rbind, xdawn_rows)
openxlsx::write.xlsx(list(CI = xdawn_results, Session_pairs = do.call(rbind, xdawn_pairs)),
                     "results/revision_xdawn_effects.xlsx")

#### C09: Longitudinal reliability ####
# Above 70% is counted separately from below 70%; exactly 70% belongs to neither.
# Streaks follow eligible test sessions. Missing results and montage changes break a streak.
reliability_rows <- list()
streak_rows <- list()

for (condition in unique(later_acc$Condition)) {
  for (classifier in sort(unique(later_acc$Classifier), method = "radix")) {
    for (montage in c("All", "A", "B")) {
      d <- subset(later_acc, Condition == condition & Classifier == classifier)
      if (montage != "All") d <- subset(d, Montage == montage)
      d <- d[order(d$Session), ]
      valid <- is.finite(d$Accuracy)
      state <- ifelse(!valid, "missing", ifelse(d$Accuracy < 0.70, "weak", "other"))
      runs <- rle(paste(d$Montage, state, sep = "_"))
      weak_runs <- grepl("_weak$", runs$values)
      ends <- cumsum(runs$lengths)
      starts <- ends - runs$lengths + 1

      reliability_rows[[length(reliability_rows) + 1]] <- data.frame(
        Condition = condition, Classifier = classifier, Montage = montage,
        n_sessions = sum(valid), n_missing = sum(!valid),
        n_above_70 = sum(d$Accuracy > 0.70, na.rm = TRUE),
        percent_above_70 = 100 * sum(d$Accuracy > 0.70, na.rm = TRUE) / sum(valid),
        n_below_70 = sum(d$Accuracy < 0.70, na.rm = TRUE),
        n_equal_70 = sum(d$Accuracy == 0.70, na.rm = TRUE),
        lower_tail_10th_pct = 100 * unname(quantile(d$Accuracy, 0.10, na.rm = TRUE)),
        longest_weak_streak = if (any(weak_runs)) max(runs$lengths[weak_runs]) else 0,
        n_weak_streaks = sum(weak_runs), Sessions = paste(d$Session[valid], collapse = ", ")
      )

      if (montage == "All") {
        for (i in which(weak_runs)) {
          indices <- starts[i]:ends[i]
          streak_rows[[length(streak_rows) + 1]] <- data.frame(
            Condition = condition, Classifier = classifier, Montage = d$Montage[starts[i]],
            n_sessions = length(indices), FirstSession = d$Session[starts[i]], LastSession = d$Session[ends[i]],
            FirstDate = d$Dates[starts[i]], LastDate = d$Dates[ends[i]], Sessions = paste(d$Session[indices], collapse = ", ")
          )
        }
      }
    }
  }
}
reliability_results <- do.call(rbind, reliability_rows)
openxlsx::write.xlsx(list(All_configurations = reliability_results, Weak_streaks = do.call(rbind, streak_rows)),
                     "results/revision_longitudinal_reliability.xlsx")

#### C10: Calibration age ####
last_sources <- aggregate(Session ~ Condition + Montage, data = source_acc, FUN = max)
names(last_sources)[names(last_sources) == "Session"] <- "CalibrationSession"
last_sources$CalibrationDate <- session_info$Dates[match(last_sources$CalibrationSession, session_info$Session)]

age_data <- merge(subset(later_acc, grepl("^trans", Condition)), last_sources, by = c("Condition", "Montage"))
age_data$CalibrationAgeDays <- as.numeric(age_data$Dates - age_data$CalibrationDate)
stopifnot(!anyNA(age_data$CalibrationAgeDays), all(age_data$CalibrationAgeDays > 0))

age_rows <- lapply(split(age_data, list(age_data$Condition, age_data$Classifier, age_data$Montage), drop = TRUE), function(d) {
  d <- d[is.finite(d$Accuracy), ]
  model <- lm(I(100 * Accuracy) ~ CalibrationAgeDays, data = d)
  rho <- if (length(unique(d$Accuracy)) > 1) cor(d$Accuracy, d$CalibrationAgeDays, method = "spearman") else NA_real_
  data.frame(
    Condition = d$Condition[1], Classifier = d$Classifier[1], Montage = d$Montage[1],
    n_sessions = nrow(d), CalibrationSession = d$CalibrationSession[1], CalibrationDate = d$CalibrationDate[1],
    min_age_days = min(d$CalibrationAgeDays), max_age_days = max(d$CalibrationAgeDays),
    spearman_rho = rho, descriptive_change_pp_per_30_days = unname(coef(model)[2]) * 30,
    Sessions = paste(sort(d$Session), collapse = ", ")
  )
})
age_results <- do.call(rbind, age_rows)
openxlsx::write.xlsx(list(All_configurations = age_results, Session_values = age_data),
                     "results/revision_calibration_age.xlsx")

# Descriptive lines only: no independence-based p-values or regression confidence bands.
age_plot <- ggplot(subset(age_data, Classifier %in% selected_classifiers),
                   aes(x = CalibrationAgeDays, y = 100 * Accuracy, colour = Classifier)) +
  geom_point() + geom_smooth(method = "lm", formula = y ~ x, se = FALSE) +
  facet_grid(Condition ~ Montage, scales = "free_x") + theme_classic() +
  labs(x = "Days since the final calibration-source session", y = "Accuracy (%)")
ggsave("results/revision_calibration_age.png", age_plot, width = 8, height = 7, dpi = 300)

#### C11: Recording transitions ####
# Five eligible sessions before and after each transition, including the transition session after.
transitions <- data.frame(Event = c("Montage change", "Tactor relocation"), Session = c(21, 36))
transitions$Dates <- session_info$Dates[match(transitions$Session, session_info$Session)]

transition_acc <- subset(later_acc, Condition == "sess3" & Classifier %in% selected_classifiers,
                         select = c(Session, Dates, Accuracy, Classifier))
transition_acc$Series <- paste("Offline Sess3", transition_acc$Classifier)
transition_acc <- transition_acc[c("Session", "Dates", "Accuracy", "Series")]
transition_acc <- rbind(transition_acc, data.frame(Session = online$Session, Dates = online$Dates,
                                                Accuracy = online$Accuracy, Series = "Original online SWLDA"))

erp <- read.csv("results/average_amplitudes_350_600_with_dates.csv", stringsAsFactors = FALSE)
erp <- subset(erp, Electrode == "Cz" & Session %in% session_info$Session)
erp <- aggregate(Mean.Amplitude ~ Session + Condition, data = erp, FUN = mean)
erp_target <- subset(erp, Condition == "Target", select = c(Session, Mean.Amplitude))
erp_nontarget <- subset(erp, Condition == "nonTarget", select = c(Session, Mean.Amplitude))
erp_values <- merge(erp_target, erp_nontarget, by = "Session", suffixes = c("_target", "_nontarget"))
stopifnot(nrow(erp_values) == nrow(session_info))
erp_values$Difference_uV <- erp_values$Mean.Amplitude_target - erp_values$Mean.Amplitude_nontarget
erp_values$Dates <- session_info$Dates[match(erp_values$Session, session_info$Session)]

transition_rows <- list()
transition_values <- list()
erp_transition_rows <- list()
for (i in seq_len(nrow(transitions))) {
  before <- tail(session_info$Session[session_info$Session < transitions$Session[i]], 5)
  after <- head(session_info$Session[session_info$Session >= transitions$Session[i]], 5)

  for (period in c("Before", "After")) {
    sessions <- if (period == "Before") before else after
    d <- subset(transition_acc, Session %in% sessions)
    transition_values[[length(transition_values) + 1]] <- data.frame(Event = transitions$Event[i], Period = period, d)

    for (series in unique(d$Series)) {
      values <- subset(d, Series == series)
      valid <- is.finite(values$Accuracy)
      transition_rows[[length(transition_rows) + 1]] <- data.frame(
        Event = transitions$Event[i], TransitionSession = transitions$Session[i], TransitionDate = transitions$Dates[i],
        Period = period, Series = series, n_sessions = sum(valid), n_missing = sum(!valid),
        mean_accuracy_pct = 100 * mean(values$Accuracy[valid]), sd_accuracy_pp = 100 * sd(values$Accuracy[valid]),
        min_accuracy_pct = 100 * min(values$Accuracy[valid]), max_accuracy_pct = 100 * max(values$Accuracy[valid]),
        Sessions = paste(values$Session[valid], collapse = ", ")
      )
    }

    values <- subset(erp_values, Session %in% sessions)
    erp_transition_rows[[length(erp_transition_rows) + 1]] <- data.frame(
      Event = transitions$Event[i], Period = period, n_sessions = nrow(values),
      target_mean_uV = mean(values$Mean.Amplitude_target), target_sd_uV = sd(values$Mean.Amplitude_target),
      nontarget_mean_uV = mean(values$Mean.Amplitude_nontarget), nontarget_sd_uV = sd(values$Mean.Amplitude_nontarget),
      difference_mean_uV = mean(values$Difference_uV), difference_sd_uV = sd(values$Difference_uV),
      Sessions = paste(values$Session, collapse = ", ")
    )
  }
}
transition_results <- do.call(rbind, transition_rows)
openxlsx::write.xlsx(list(Accuracy_summary = transition_results, Accuracy_values = do.call(rbind, transition_values),
                        Cz_ERP_summary = do.call(rbind, erp_transition_rows), Cz_ERP_values = erp_values, Events = transitions),
                     "results/revision_recording_transitions.xlsx")

timeline_values <- rbind(
  data.frame(Dates = erp_values$Dates, Value = erp_values$Mean.Amplitude_target, Series = "Cz target", Panel = "A: Cz ERP amplitude (microvolts)"),
  data.frame(Dates = erp_values$Dates, Value = erp_values$Mean.Amplitude_nontarget, Series = "Cz non-target", Panel = "A: Cz ERP amplitude (microvolts)"),
  data.frame(Dates = transition_acc$Dates, Value = 100 * transition_acc$Accuracy, Series = transition_acc$Series, Panel = "B: Tactor-selection accuracy (%)")
)
timeline_plot <- ggplot(timeline_values, aes(x = Dates, y = Value, colour = Series, group = Series)) +
  annotate("rect", xmin = min(session_info$Dates), xmax = transitions$Dates[1],
           ymin = -Inf, ymax = Inf, fill = "grey93", alpha = 0.6) +
  annotate("rect", xmin = transitions$Dates[2], xmax = max(session_info$Dates),
           ymin = -Inf, ymax = Inf, fill = "grey93", alpha = 0.6) +
  geom_line() + geom_point(size = 1) +
  geom_vline(data = transitions, aes(xintercept = as.numeric(Dates)), linetype = "dashed", colour = "grey35") +
  facet_grid(Panel ~ ., scales = "free_y") + theme_classic() +
  scale_x_date(date_breaks = "1 month", date_labels = "%b\n%Y") +
  theme(legend.position = "bottom", legend.text = element_text(size = 8)) +
  guides(colour = guide_legend(ncol = 2)) +
  labs(x = "Recording date", y = NULL, colour = NULL,
       caption = "Dashed lines: montage change (12 Dec 2020) and tactor relocation (25 Feb 2021). Descriptive results.")
ggsave("results/revision_recording_timeline.png", timeline_plot, width = 8, height = 7, dpi = 300)
svg("results/revision_recording_timeline.svg", width = 8, height = 7)
print(timeline_plot)
dev.off()

#### C12: Computational time ####
# These are total timed batches, not separate measurements of fitting and prediction.
time_rows <- lapply(split(fit_status, list(fit_status$Condition, fit_status$Classifier, fit_status$Montage, fit_status$FitAttempted), drop = TRUE), function(d) {
  data.frame(
    Condition = d$Condition[1], Classifier = d$Classifier[1], Montage = d$Montage[1], FitAttempted = d$FitAttempted[1],
    n_batches = nrow(d), n_missing_predictions = sum(d$PredictionMissing),
    mean_time_s = mean(d$Time_s), sd_time_s = sd(d$Time_s), median_time_s = median(d$Time_s),
    iqr_time_s = IQR(d$Time_s), min_time_s = min(d$Time_s), max_time_s = max(d$Time_s),
    percentile_95_time_s = unname(quantile(d$Time_s, 0.95)), Sessions = paste(sort(d$Session), collapse = ", ")
  )
})
time_results <- do.call(rbind, time_rows)
openxlsx::write.xlsx(time_results, "results/revision_computational_time.xlsx")

#### C13: Theoretical ITR and modeled BCI utility ####
# Nominal stimulation time from the protocol, applied equally to both references.
choices <- 6
repetitions <- 8
stimulus_duration_s <- 0.220
interstimulus_interval_s <- 0.400
selection_time_s <- choices * repetitions * (stimulus_duration_s + interstimulus_interval_s)

itr_candidates <- subset(later_acc, Session %in% expected_sessions)
ranking_rows <- lapply(split(itr_candidates, list(itr_candidates$Condition, itr_candidates$Classifier), drop = TRUE), function(d) {
  data.frame(Condition = d$Condition[1], Classifier = d$Classifier[1], n_sessions = sum(is.finite(d$Accuracy)),
             mean_accuracy_pct = 100 * mean(d$Accuracy, na.rm = TRUE),
             Complete = all(is.finite(d$Accuracy)) && setequal(d$Session, expected_sessions))
})
itr_ranking <- do.call(rbind, ranking_rows)
itr_ranking <- itr_ranking[order(!itr_ranking$Complete, -itr_ranking$mean_accuracy_pct, itr_ranking$Condition, itr_ranking$Classifier), ]
best <- subset(itr_ranking, Complete)[1, ]
stopifnot(nrow(best) == 1, !anyNA(best))

offline_reference <- subset(itr_candidates, Condition == best$Condition & Classifier == best$Classifier,
                            select = c(Session, Montage, Accuracy))
offline_reference$Reference <- paste("Offline", best$Condition, best$Classifier)
online_reference <- subset(online, Session %in% expected_sessions, select = c(Session, Montage, Accuracy))
online_reference$Reference <- "Original online SWLDA"
itr_data <- rbind(online_reference, offline_reference)
stopifnot(nrow(itr_data) == 2 * length(expected_sessions), !anyNA(itr_data$Accuracy))

theoretical_itr <- function(accuracy, selection_time_s, choices = 6) {
  stopifnot(all(is.finite(accuracy)), all(accuracy >= 0 & accuracy <= 1), all(is.finite(selection_time_s)), all(selection_time_s > 0))
  correct <- ifelse(accuracy == 0, 0, accuracy * log2(accuracy))
  errors <- ifelse(accuracy == 1, 0, (1 - accuracy) * log2((1 - accuracy) / (choices - 1)))
  bits <- pmax(0, log2(choices) + correct + errors)
  60 * bits / selection_time_s
}

itr_values <- data.frame(itr_data, TimeDefinition = "Nominal protocol stimulation time", SelectionTime_s = selection_time_s)
itr_values$TheoreticalITR_bits_min <- theoretical_itr(itr_values$Accuracy, itr_values$SelectionTime_s, choices = choices)
itr_values$BelowChance <- itr_values$Accuracy < 1 / 6
# Hypothetical backspace model: one selection produces one symbol or attempts one deletion.
# Ordinary and corrective selections have the same accuracy and nominal duration.
itr_values$ModeledUtility_symbols_min <- 60 / itr_values$SelectionTime_s * pmax(0, 2 * itr_values$Accuracy - 1)

itr_rows <- lapply(split(itr_values, list(itr_values$Reference, itr_values$TimeDefinition), drop = TRUE), function(d) {
  ci <- bootstrap_ci(d$TheoreticalITR_bits_min, d$Montage, 1)
  utility_ci <- bootstrap_ci(d$ModeledUtility_symbols_min, d$Montage, 1)
  data.frame(
    Reference = d$Reference[1], TimeDefinition = d$TimeDefinition[1], n_sessions = nrow(d),
    mean_accuracy_pct = 100 * mean(d$Accuracy), mean_selection_time_s = mean(d$SelectionTime_s),
    mean_ITR_bits_min = mean(d$TheoreticalITR_bits_min), sd_ITR_bits_min = sd(d$TheoreticalITR_bits_min),
    ci_low_bits_min = ci[1], ci_high_bits_min = ci[2], n_below_chance = sum(d$BelowChance),
    mean_modeled_utility_symbols_min = mean(d$ModeledUtility_symbols_min),
    sd_modeled_utility_symbols_min = sd(d$ModeledUtility_symbols_min),
    ci_low_utility_symbols_min = utility_ci[1], ci_high_utility_symbols_min = utility_ci[2],
    n_zero_modeled_utility = sum(d$ModeledUtility_symbols_min == 0),
    Sessions = paste(sort(d$Session), collapse = ", ")
  )
})
itr_results <- do.call(rbind, itr_rows)
openxlsx::write.xlsx(list(Summary = itr_results, Session_values = itr_values),
                     "results/revision_theoretical_itr.xlsx")

