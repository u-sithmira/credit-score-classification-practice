
# ============================================================
# CREDIT SCORE ANALYSIS
# 06, 07, 08 - DATA MODELLING
# DECISION TREE, KNN AND K-MEANS
# ============================================================


# ============================================================
# 1. Load packages
# ============================================================

library(tidyverse)
library(recipes)
library(rpart)
library(rpart.plot)
library(FNN)
library(cluster)

set.seed(42)


# ============================================================
# 2. Load model-ready datasets
# ============================================================

tree_data <- readRDS(
  "../data/model_ready/Decision-Tree-Data.rds"
)

knn_data <- readRDS(
  "../data/model_ready/KNN-Data.rds"
)

kmeans_data <- readRDS(
  "../data/model_ready/KMeans-Data.rds"
)

resampling_data <- readRDS(
  "../data/model_ready/Classification-Resampling.rds"
)

credit_levels <- c(
  "Poor",
  "Standard",
  "Good"
)

stopifnot(
  identical(
    tree_data$train$Credit_Score,
    knn_data$train$Credit_Score
  ),
  identical(
    tree_data$test$Credit_Score,
    knn_data$test$Credit_Score
  ),
  identical(
    tree_data$test_customer_ids,
    knn_data$test_customer_ids
  ),
  length(resampling_data$fold_id) ==
    nrow(resampling_data$train),
  !anyNA(resampling_data$fold_id)
)


# ============================================================
# 3. Configure output directories
# ============================================================

model_dir <- "../models"

tree_output <- "../outputs/decision_tree"
knn_output <- "../outputs/knn"
kmeans_output <- "../outputs/kmeans"

directories <- c(
  model_dir,
  tree_output,
  knn_output,
  kmeans_output
)

for (directory in directories) {
  
  dir.create(
    directory,
    recursive = TRUE,
    showWarnings = FALSE
  )
}

theme_set(
  theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(face = "bold"),
      panel.grid.minor = element_blank()
    )
)


# ============================================================
# 4. Reusable classification evaluation functions
# ============================================================

classification_metrics <- function(actual, predicted) {
  
  actual <- factor(
    actual,
    levels = credit_levels
  )
  
  predicted <- factor(
    predicted,
    levels = credit_levels
  )
  
  stopifnot(
    length(actual) == length(predicted),
    length(actual) > 0,
    !anyNA(actual),
    !anyNA(predicted)
  )
  
  cm <- table(
    Actual = actual,
    Predicted = predicted
  )
  
  tp <- diag(cm)
  fp <- colSums(cm) - tp
  fn <- rowSums(cm) - tp
  
  precision <- ifelse(
    tp + fp > 0,
    tp / (tp + fp),
    0
  )
  
  recall <- ifelse(
    tp + fn > 0,
    tp / (tp + fn),
    0
  )
  
  f1 <- ifelse(
    precision + recall > 0,
    2 * precision * recall /
      (precision + recall),
    0
  )
  
  tibble(
    Accuracy = sum(tp) / sum(cm),
    Macro_Precision = mean(precision),
    Macro_Recall = mean(recall),
    Macro_F1 = mean(f1)
  )
}

# Convert predictors into numerical matrices

predictor_matrix <- function(data) {
  
  result <- data %>%
    select(-any_of("Credit_Score")) %>%
    as.matrix()
  
  stopifnot(
    is.numeric(result),
    all(is.finite(result))
  )
  
  result
}


# ============================================================
# 5. Prepare cross-validation folds
# ============================================================

raw_train <- resampling_data$train

fold_id <- resampling_data$fold_id

folds <- sort(unique(fold_id))

stopifnot(length(folds) >= 2)

# Verify that each customer belongs to only one fold

fold_check <- tibble(
  Customer_ID = resampling_data$customer_ids,
  Fold = fold_id
) %>%
  group_by(Customer_ID) %>%
  summarise(
    Number_of_Folds = n_distinct(Fold),
    .groups = "drop"
  )

stopifnot(
  all(fold_check$Number_of_Folds == 1)
)


# ============================================================
# PHASE 06 - DECISION TREE CLASSIFICATION
# ============================================================


# ============================================================
# 6. Define Decision Tree tuning parameters
# ============================================================

cp_values <- c(
  0.0005,
  0.001,
  0.002,
  0.005,
  0.01,
  0.02,
  0.05
)

tree_cv_results <- list()


# ============================================================
# 7. Decision Tree grouped cross-validation
# ============================================================

for (fold in folds) {
  
  cat(
    "Decision Tree - Fold:",
    fold,
    "\n"
  )
  
  fold_train <- raw_train[
    fold_id != fold, ,
    drop = FALSE
  ]
  
  fold_validation <- raw_train[
    fold_id == fold, ,
    drop = FALSE
  ]
  
  # Fit preprocessing only on the training fold
  
  fold_recipe <- prep(
    resampling_data$tree_recipe,
    training = fold_train
  )
  
  fold_train_processed <- bake(
    fold_recipe,
    new_data = fold_train
  )
  
  fold_validation_processed <- bake(
    fold_recipe,
    new_data = fold_validation
  )
  
  # Grow a tree before pruning
  
  fold_tree <- rpart(
    Credit_Score ~ .,
    data = fold_train_processed,
    method = "class",
    
    control = rpart.control(
      cp = min(cp_values),
      minsplit = 30,
      minbucket = 10,
      maxdepth = 15,
      xval = 0
    )
  )
  
  # Evaluate each complexity parameter
  
  for (cp in cp_values) {
    
    pruned_tree <- prune(
      fold_tree,
      cp = cp
    )
    
    predictions <- predict(
      pruned_tree,
      newdata = fold_validation_processed,
      type = "class"
    )
    
    metrics <- classification_metrics(
      fold_validation_processed$Credit_Score,
      predictions
    )
    
    tree_cv_results[[
      length(tree_cv_results) + 1
    ]] <- metrics %>%
      mutate(
        Fold = fold,
        CP = cp
      )
  }
}


# ============================================================
# 8. Select optimal complexity parameter
# ============================================================

tree_cv_results <- bind_rows(
  tree_cv_results
)

tree_tuning <- tree_cv_results %>%
  group_by(CP) %>%
  summarise(
    Mean_Accuracy = mean(Accuracy),
    Mean_Macro_F1 = mean(Macro_F1),
    SD_Macro_F1 = sd(Macro_F1),
    .groups = "drop"
  ) %>%
  arrange(
    desc(Mean_Macro_F1),
    desc(CP)
  )

best_cp <- tree_tuning$CP[1]

print(tree_tuning)

cat(
  "Optimal Decision Tree CP:",
  best_cp,
  "\n"
)

write_csv(
  tree_cv_results,
  file.path(
    tree_output,
    "Decision-Tree-CV-Results.csv"
  )
)

write_csv(
  tree_tuning,
  file.path(
    tree_output,
    "Decision-Tree-Tuning.csv"
  )
)


# ============================================================
# 9. Train final Decision Tree
# ============================================================

full_tree <- rpart(
  Credit_Score ~ .,
  data = tree_data$train,
  method = "class",
  
  control = rpart.control(
    cp = min(cp_values),
    minsplit = 30,
    minbucket = 10,
    maxdepth = 15,
    xval = 0
  )
)

decision_tree_model <- prune(
  full_tree,
  cp = best_cp
)

print(decision_tree_model)

printcp(decision_tree_model)


# ============================================================
# 10. Decision Tree testing predictions
# ============================================================

tree_predictions <- predict(
  decision_tree_model,
  newdata = tree_data$test,
  type = "class"
)

tree_probabilities <- predict(
  decision_tree_model,
  newdata = tree_data$test,
  type = "prob"
)

tree_metrics <- classification_metrics(
  tree_data$test$Credit_Score,
  tree_predictions
)

print(tree_metrics)

tree_confusion_matrix <- table(
  Actual = tree_data$test$Credit_Score,
  Predicted = tree_predictions
)

print(tree_confusion_matrix)


# ============================================================
# 11. Decision Tree visualization
# ============================================================

# Display the final fitted tree

rpart.plot(
  decision_tree_model,
  type = 2,
  extra = 104,
  fallen.leaves = TRUE,
  box.palette = "auto",
  main = "Credit Score Classification - Decision Tree"
)

# Export the final fitted tree

png(
  file.path(
    tree_output,
    "Decision-Tree.png"
  ),
  width = 3000,
  height = 2000,
  res = 200
)

rpart.plot(
  decision_tree_model,
  type = 2,
  extra = 104,
  fallen.leaves = TRUE,
  box.palette = "auto",
  main = "Credit Score Classification - Decision Tree"
)

dev.off()


# ============================================================
# 12. Decision Tree variable importance
# ============================================================

importance <- decision_tree_model$variable.importance

if (length(importance) > 0) {
  
  tree_importance <- tibble(
    Feature = names(importance),
    Importance = as.numeric(importance)
  ) %>%
    mutate(
      Relative_Importance =
        Importance / sum(Importance) * 100
    ) %>%
    arrange(desc(Importance))
  
  print(tree_importance)
  
  importance_plot <- tree_importance %>%
    slice_max(
      Importance,
      n = 15,
      with_ties = FALSE
    ) %>%
    ggplot(
      aes(
        x = reorder(Feature, Importance),
        y = Relative_Importance
      )
    ) +
    geom_col(fill = "steelblue") +
    coord_flip() +
    labs(
      title = "Decision Tree Feature Importance",
      x = "Predictor",
      y = "Relative Importance (%)"
    )
  
  print(importance_plot)
  
  ggsave(
    file.path(
      tree_output,
      "Decision-Tree-Variable-Importance.png"
    ),
    plot = importance_plot,
    width = 10,
    height = 7,
    dpi = 300
  )
  
  write_csv(
    tree_importance,
    file.path(
      tree_output,
      "Decision-Tree-Variable-Importance.csv"
    )
  )
}


# ============================================================
# 13. Decision Tree tuning visualization
# ============================================================

tree_tuning_plot <- ggplot(
  tree_tuning,
  aes(
    x = CP,
    y = Mean_Macro_F1
  )
) +
  geom_line(colour = "steelblue") +
  geom_point(
    colour = "steelblue",
    size = 3
  ) +
  geom_vline(
    xintercept = best_cp,
    linetype = "dashed",
    colour = "red"
  ) +
  scale_x_log10() +
  labs(
    title = "Decision Tree Hyperparameter Tuning",
    x = "Complexity Parameter",
    y = "Mean Cross-validation Macro F1"
  )

print(tree_tuning_plot)

ggsave(
  file.path(
    tree_output,
    "Decision-Tree-Tuning.png"
  ),
  plot = tree_tuning_plot,
  width = 9,
  height = 6,
  dpi = 300
)


# ============================================================
# 14. Save Decision Tree outputs
# ============================================================

saveRDS(
  list(
    model = decision_tree_model,
    preprocessing = tree_data$recipe,
    best_cp = best_cp
  ),
  file.path(
    model_dir,
    "Decision-Tree-Model.rds"
  )
)

tree_prediction_results <- tibble(
  Customer_ID = tree_data$test_customer_ids,
  Actual = tree_data$test$Credit_Score,
  Predicted = tree_predictions
) %>%
  bind_cols(
    as_tibble(
      tree_probabilities,
      .name_repair = "check_unique"
    ) %>%
      rename_with(
        ~ paste0("Probability_", .x)
      )
  )

write_csv(
  tree_prediction_results,
  file.path(
    tree_output,
    "Decision-Tree-Predictions.csv"
  )
)

write_csv(
  tree_metrics,
  file.path(
    tree_output,
    "Decision-Tree-Metrics.csv"
  )
)

saveRDS(
  tree_confusion_matrix,
  file.path(
    tree_output,
    "Decision-Tree-Confusion-Matrix.rds"
  )
)

message("Decision Tree modelling completed.")


# ============================================================
# PHASE 07 - K-NEAREST NEIGHBOURS CLASSIFICATION
# ============================================================


# ============================================================
# 15. Define KNN tuning parameters
# ============================================================

k_values <- c(
  3, 5, 7, 9, 11,
  15, 21, 31
)

# Restrict k to feasible values

smallest_training_fold <- min(
  sapply(
    folds,
    function(fold) sum(fold_id != fold)
  )
)

k_values <- k_values[
  k_values <= smallest_training_fold
]

stopifnot(length(k_values) > 0)

knn_cv_results <- list()


# ============================================================
# 16. Reusable KNN voting function
# ============================================================

knn_vote <- function(
    neighbour_indices,
    training_labels,
    k
) {
  
  neighbour_indices <- neighbour_indices[
    ,
    seq_len(k),
    drop = FALSE
  ]
  
  training_labels <- factor(
    training_labels,
    levels = credit_levels
  )
  
  neighbour_labels <- matrix(
    as.integer(training_labels)[
      neighbour_indices
    ],
    nrow = nrow(neighbour_indices),
    ncol = k
  )
  
  votes <- sapply(
    seq_along(credit_levels),
    function(class_number) {
      rowSums(
        neighbour_labels == class_number
      )
    }
  )
  
  votes <- matrix(
    votes,
    nrow = nrow(neighbour_indices),
    ncol = length(credit_levels)
  )
  
  # Resolve tied votes using fixed class ordering
  
  predicted <- factor(
    credit_levels[
      max.col(
        votes,
        ties.method = "first"
      )
    ],
    levels = credit_levels
  )
  
  probabilities <- votes / k
  
  colnames(probabilities) <- credit_levels
  
  list(
    predicted = predicted,
    probabilities = probabilities
  )
}


# ============================================================
# 17. KNN grouped cross-validation
# ============================================================

for (fold in folds) {
  
  cat(
    "KNN - Fold:",
    fold,
    "\n"
  )
  
  fold_train <- raw_train[
    fold_id != fold, ,
    drop = FALSE
  ]
  
  fold_validation <- raw_train[
    fold_id == fold, ,
    drop = FALSE
  ]
  
  # Fit preprocessing separately for each fold
  
  fold_recipe <- prep(
    resampling_data$knn_recipe,
    training = fold_train
  )
  
  fold_train_processed <- bake(
    fold_recipe,
    new_data = fold_train
  )
  
  fold_validation_processed <- bake(
    fold_recipe,
    new_data = fold_validation
  )
  
  x_train <- predictor_matrix(
    fold_train_processed
  )
  
  x_validation <- predictor_matrix(
    fold_validation_processed
  )
  
  y_train <- fold_train_processed$Credit_Score
  
  y_validation <-
    fold_validation_processed$Credit_Score
  
  # Search neighbours once per fold.
  # Reuse the results for every candidate k.
  
  neighbours <- FNN::get.knnx(
    data = x_train,
    query = x_validation,
    k = max(k_values),
    algorithm = "kd_tree"
  )
  
  for (k in k_values) {
    
    result <- knn_vote(
      neighbour_indices = neighbours$nn.index,
      training_labels = y_train,
      k = k
    )
    
    metrics <- classification_metrics(
      y_validation,
      result$predicted
    )
    
    knn_cv_results[[
      length(knn_cv_results) + 1
    ]] <- metrics %>%
      mutate(
        Fold = fold,
        K = k
      )
  }
}


# ============================================================
# 18. Select optimal number of neighbours
# ============================================================

knn_cv_results <- bind_rows(
  knn_cv_results
)

knn_tuning <- knn_cv_results %>%
  group_by(K) %>%
  summarise(
    Mean_Accuracy = mean(Accuracy),
    Mean_Macro_F1 = mean(Macro_F1),
    SD_Macro_F1 = sd(Macro_F1),
    .groups = "drop"
  ) %>%
  arrange(
    desc(Mean_Macro_F1),
    K
  )

best_k <- knn_tuning$K[1]

print(knn_tuning)

cat(
  "Optimal KNN neighbours:",
  best_k,
  "\n"
)

write_csv(
  knn_cv_results,
  file.path(
    knn_output,
    "KNN-CV-Results.csv"
  )
)

write_csv(
  knn_tuning,
  file.path(
    knn_output,
    "KNN-Tuning.csv"
  )
)


# ============================================================
# 19. Generate final KNN predictions
# ============================================================

knn_train_x <- predictor_matrix(
  knn_data$train
)

knn_test_x <- predictor_matrix(
  knn_data$test
)

knn_train_y <- knn_data$train$Credit_Score

knn_test_y <- knn_data$test$Credit_Score

final_neighbours <- FNN::get.knnx(
  data = knn_train_x,
  query = knn_test_x,
  k = best_k,
  algorithm = "kd_tree"
)

knn_result <- knn_vote(
  neighbour_indices =
    final_neighbours$nn.index,
  training_labels = knn_train_y,
  k = best_k
)

knn_predictions <- knn_result$predicted

knn_probabilities <- knn_result$probabilities

knn_metrics <- classification_metrics(
  knn_test_y,
  knn_predictions
)

print(knn_metrics)

knn_confusion_matrix <- table(
  Actual = knn_test_y,
  Predicted = knn_predictions
)

print(knn_confusion_matrix)


# ============================================================
# 20. KNN tuning visualization
# ============================================================

knn_tuning_plot <- ggplot(
  knn_tuning,
  aes(
    x = K,
    y = Mean_Macro_F1
  )
) +
  geom_line(colour = "steelblue") +
  geom_point(
    colour = "steelblue",
    size = 3
  ) +
  geom_vline(
    xintercept = best_k,
    linetype = "dashed",
    colour = "red"
  ) +
  scale_x_continuous(
    breaks = k_values
  ) +
  labs(
    title = "KNN Hyperparameter Tuning",
    x = "Number of Neighbours",
    y = "Mean Cross-validation Macro F1"
  )

print(knn_tuning_plot)

ggsave(
  file.path(
    knn_output,
    "KNN-Tuning.png"
  ),
  plot = knn_tuning_plot,
  width = 9,
  height = 6,
  dpi = 300
)


# ============================================================
# 21. Save KNN model and outputs
# ============================================================

# KNN is a lazy-learning algorithm.
# Store training observations, labels and optimal k.

knn_model <- list(
  k = best_k,
  training_predictors = knn_train_x,
  training_labels = knn_train_y,
  preprocessing = knn_data$recipe,
  class_levels = credit_levels
)

saveRDS(
  knn_model,
  file.path(
    model_dir,
    "KNN-Model.rds"
  )
)

knn_prediction_results <- tibble(
  Customer_ID = knn_data$test_customer_ids,
  Actual = knn_test_y,
  Predicted = knn_predictions
) %>%
  bind_cols(
    as_tibble(knn_probabilities) %>%
      rename_with(
        ~ paste0("Probability_", .x)
      )
  )

write_csv(
  knn_prediction_results,
  file.path(
    knn_output,
    "KNN-Predictions.csv"
  )
)

write_csv(
  knn_metrics,
  file.path(
    knn_output,
    "KNN-Metrics.csv"
  )
)

saveRDS(
  knn_confusion_matrix,
  file.path(
    knn_output,
    "KNN-Confusion-Matrix.rds"
  )
)

message("KNN modelling completed.")


# ============================================================
# PHASE 08 - K-MEANS CUSTOMER SEGMENTATION
# ============================================================


# ============================================================
# 22. Prepare clustering matrices
# ============================================================

cluster_train <- as.matrix(
  kmeans_data$train
)

cluster_test <- as.matrix(
  kmeans_data$test
)

stopifnot(
  all(is.finite(cluster_train)),
  all(is.finite(cluster_test)),
  identical(
    colnames(cluster_train),
    colnames(cluster_test)
  ),
  nrow(cluster_train) >= 3,
  nrow(cluster_test) > 0
)

cat(
  "Training customers:",
  nrow(cluster_train),
  "\n"
)

cat(
  "Testing customers:",
  nrow(cluster_test),
  "\n"
)


# ============================================================
# 23. Define candidate cluster counts
# ============================================================

maximum_k <- min(
  10,
  nrow(unique(cluster_train)),
  nrow(cluster_train) - 1
)

stopifnot(maximum_k >= 2)

cluster_k_values <- 2:maximum_k

# Use a fixed sample for silhouette evaluation.
# This reduces memory and computational requirements.

set.seed(42)

silhouette_indices <- sample(
  seq_len(nrow(cluster_train)),
  size = min(
    2000,
    nrow(cluster_train)
  )
)

silhouette_distances <- dist(
  cluster_train[
    silhouette_indices, ,
    drop = FALSE
  ]
)


# ============================================================
# 24. Reusable silhouette evaluation function
# ============================================================

calculate_silhouette <- function(
    cluster_labels,
    distance_matrix
) {
  
  cluster_labels <- as.integer(
    factor(cluster_labels)
  )
  
  number_of_clusters <- n_distinct(
    cluster_labels
  )
  
  if (
    number_of_clusters < 2 ||
    number_of_clusters >= length(cluster_labels)
  ) {
    return(NA_real_)
  }
  
  silhouette_result <- silhouette(
    cluster_labels,
    distance_matrix
  )
  
  mean(
    silhouette_result[, "sil_width"]
  )
}


# ============================================================
# 25. K-means cluster tuning
# ============================================================

cluster_models <- list()
cluster_tuning <- list()

for (k in cluster_k_values) {
  
  cat(
    "K-means - Number of clusters:",
    k,
    "\n"
  )
  
  set.seed(42 + k)
  
  model <- kmeans(
    cluster_train,
    centers = k,
    nstart = 25,
    iter.max = 200
  )
  
  if (
    !is.null(model$ifault) &&
    model$ifault != 0
  ) {
    warning(
      paste("K-means convergence issue for k =", k)
    )
    next
  }
  
  sampled_labels <- model$cluster[
    silhouette_indices
  ]
  
  silhouette_score <- calculate_silhouette(
    sampled_labels,
    silhouette_distances
  )
  
  cluster_models[[as.character(k)]] <- model
  
  cluster_tuning[[
    length(cluster_tuning) + 1
  ]] <- tibble(
    K = k,
    Total_WithinSS = model$tot.withinss,
    BetweenSS = model$betweenss,
    TotalSS = model$totss,
    Explained_Variance = ifelse(
      model$totss > 0,
      model$betweenss / model$totss,
      NA_real_
    ),
    Silhouette = silhouette_score,
    Smallest_Cluster = min(model$size)
  )
}

cluster_tuning <- bind_rows(
  cluster_tuning
)

stopifnot(
  nrow(cluster_tuning) > 0,
  any(is.finite(cluster_tuning$Silhouette))
)

print(cluster_tuning)


# ============================================================
# 26. Elbow method
# ============================================================

# Calculate WSS for one cluster as the starting point

one_cluster_wss <- sum(
  scale(
    cluster_train,
    center = TRUE,
    scale = FALSE
  )^2
)

elbow_data <- bind_rows(
  tibble(
    K = 1,
    Total_WithinSS = one_cluster_wss
  ),
  cluster_tuning %>%
    select(K, Total_WithinSS)
) %>%
  arrange(K)

elbow_plot <- ggplot(
  elbow_data,
  aes(
    x = K,
    y = Total_WithinSS
  )
) +
  geom_line(colour = "steelblue") +
  geom_point(
    colour = "steelblue",
    size = 3
  ) +
  scale_x_continuous(
    breaks = 1:maximum_k
  ) +
  labs(
    title = "K-means Elbow Method",
    x = "Number of Clusters",
    y = "Total Within-cluster Sum of Squares"
  )

print(elbow_plot)

ggsave(
  file.path(
    kmeans_output,
    "KMeans-Elbow-Method.png"
  ),
  plot = elbow_plot,
  width = 9,
  height = 6,
  dpi = 300
)


# ============================================================
# 27. Select optimal cluster count
# ============================================================

best_cluster_k <- cluster_tuning %>%
  filter(is.finite(Silhouette)) %>%
  arrange(
    desc(Silhouette),
    K
  ) %>%
  slice(1) %>%
  pull(K)

cat(
  "Selected number of clusters:",
  best_cluster_k,
  "\n"
)

silhouette_plot <- ggplot(
  cluster_tuning,
  aes(
    x = K,
    y = Silhouette
  )
) +
  geom_line(colour = "seagreen") +
  geom_point(
    colour = "seagreen",
    size = 3
  ) +
  geom_vline(
    xintercept = best_cluster_k,
    linetype = "dashed",
    colour = "red"
  ) +
  scale_x_continuous(
    breaks = cluster_k_values
  ) +
  labs(
    title = "K-means Silhouette Analysis",
    x = "Number of Clusters",
    y = "Mean Silhouette Score"
  )

print(silhouette_plot)

ggsave(
  file.path(
    kmeans_output,
    "KMeans-Silhouette-Analysis.png"
  ),
  plot = silhouette_plot,
  width = 9,
  height = 6,
  dpi = 300
)

write_csv(
  cluster_tuning,
  file.path(
    kmeans_output,
    "KMeans-Tuning.csv"
  )
)


# ============================================================
# 28. Select final K-means model
# ============================================================

kmeans_model <- cluster_models[[
  as.character(best_cluster_k)
]]

print(kmeans_model$size)

print(kmeans_model$centers)

cat(
  "Total within-cluster sum of squares:",
  kmeans_model$tot.withinss,
  "\n"
)

training_clusters <- kmeans_model$cluster


# ============================================================
# 29. Assign testing customers to existing centroids
# ============================================================

# Do not fit a new clustering model to testing customers.

assign_clusters <- function(data, centers) {
  
  squared_distances <- vapply(
    seq_len(nrow(centers)),
    function(i) {
      
      rowSums(
        sweep(
          data,
          2,
          centers[i, ],
          FUN = "-"
        )^2
      )
    },
    numeric(nrow(data))
  )
  
  squared_distances <- matrix(
    squared_distances,
    nrow = nrow(data),
    ncol = nrow(centers)
  )
  
  cluster_assignment <- max.col(
    -squared_distances,
    ties.method = "first"
  )
  
  nearest_distance <- squared_distances[
    cbind(
      seq_len(nrow(data)),
      cluster_assignment
    )
  ]
  
  list(
    cluster = cluster_assignment,
    squared_distance = nearest_distance
  )
}

test_assignment <- assign_clusters(
  cluster_test,
  kmeans_model$centers
)

testing_clusters <- test_assignment$cluster


# ============================================================
# 30. K-means evaluation
# ============================================================

set.seed(42)

test_silhouette_indices <- sample(
  seq_len(nrow(cluster_test)),
  size = min(
    2000,
    nrow(cluster_test)
  )
)

test_silhouette <- calculate_silhouette(
  testing_clusters[test_silhouette_indices],
  dist(
    cluster_test[
      test_silhouette_indices, ,
      drop = FALSE
    ]
  )
)

training_silhouette <- cluster_tuning %>%
  filter(K == best_cluster_k) %>%
  pull(Silhouette)

kmeans_metrics <- tibble(
  Number_of_Clusters = best_cluster_k,
  
  Training_Silhouette =
    training_silhouette,
  
  Testing_Silhouette =
    test_silhouette,
  
  Training_WithinSS =
    kmeans_model$tot.withinss,
  
  Training_Mean_Squared_Distance =
    kmeans_model$tot.withinss /
    nrow(cluster_train),
  
  Testing_Mean_Squared_Distance =
    mean(test_assignment$squared_distance),
  
  Explained_Variance =
    kmeans_model$betweenss /
    kmeans_model$totss
)

print(kmeans_metrics)

write_csv(
  kmeans_metrics,
  file.path(
    kmeans_output,
    "KMeans-Metrics.csv"
  )
)


# ============================================================
# 31. Cluster visualization using PCA
# ============================================================

# PCA is used only to visualize the fitted clusters.
# It is not used to train the K-means model.

stopifnot(ncol(cluster_train) >= 2)

pca_model <- prcomp(
  cluster_train,
  center = FALSE,
  scale. = FALSE
)

variance_explained <- (
  pca_model$sdev^2 /
    sum(pca_model$sdev^2)
) * 100

cluster_visualization_data <- tibble(
  Customer_ID =
    kmeans_data$train_customer_ids,
  
  PC1 = pca_model$x[, 1],
  
  PC2 = pca_model$x[, 2],
  
  Cluster = factor(training_clusters)
)

cluster_plot <- ggplot(
  cluster_visualization_data,
  aes(
    x = PC1,
    y = PC2,
    colour = Cluster
  )
) +
  geom_point(
    alpha = 0.5,
    size = 1.5
  ) +
  labs(
    title = "Customer Financial Segmentation",
    subtitle = paste(
      "K-means with",
      best_cluster_k,
      "clusters"
    ),
    x = paste0(
      "PC1 (",
      round(variance_explained[1], 1),
      "% variance)"
    ),
    y = paste0(
      "PC2 (",
      round(variance_explained[2], 1),
      "% variance)"
    )
  )

print(cluster_plot)

ggsave(
  file.path(
    kmeans_output,
    "KMeans-Cluster-Visualization.png"
  ),
  plot = cluster_plot,
  width = 11,
  height = 8,
  dpi = 300
)


# ============================================================
# 32. Generate customer cluster assignments
# ============================================================

cluster_assignments <- bind_rows(
  
  tibble(
    Customer_ID =
      kmeans_data$train_customer_ids,
    
    Cluster = training_clusters,
    
    Partition = "Training"
  ),
  
  tibble(
    Customer_ID =
      kmeans_data$test_customer_ids,
    
    Cluster = testing_clusters,
    
    Partition = "Testing"
  )
)

stopifnot(
  !anyDuplicated(
    cluster_assignments$Customer_ID
  )
)

write_csv(
  cluster_assignments,
  file.path(
    kmeans_output,
    "Customer-Cluster-Assignments.csv"
  )
)


# ============================================================
# 33. Customer cluster profiles
# ============================================================

# Use original, unstandardized financial variables
# to support business interpretation.

stopifnot(
  identical(
    kmeans_data$train_original$Customer_ID,
    kmeans_data$train_customer_ids
  )
)

cluster_profiles <- kmeans_data$train_original %>%
  mutate(
    Cluster = factor(training_clusters)
  ) %>%
  select(-Customer_ID) %>%
  group_by(Cluster) %>%
  summarise(
    Customers = n(),
    
    across(
      where(is.numeric),
      ~ if (all(is.na(.x))) {
        NA_real_
      } else {
        median(.x, na.rm = TRUE)
      }
    ),
    
    .groups = "drop"
  ) %>%
  mutate(
    Customer_Percentage =
      Customers / sum(Customers) * 100
  )

print(
  cluster_profiles,
  width = Inf
)

write_csv(
  cluster_profiles,
  file.path(
    kmeans_output,
    "Customer-Cluster-Profiles.csv"
  )
)


# ============================================================
# 34. Cluster size visualization
# ============================================================

cluster_size_plot <- cluster_profiles %>%
  ggplot(
    aes(
      x = Cluster,
      y = Customers,
      fill = Cluster
    )
  ) +
  geom_col(width = 0.65) +
  geom_text(
    aes(
      label = paste0(
        round(Customer_Percentage, 1),
        "%"
      )
    ),
    vjust = -0.5
  ) +
  scale_y_continuous(
    expand = expansion(
      mult = c(0, 0.12)
    )
  ) +
  labs(
    title = "Customer Distribution Across Clusters",
    x = "Cluster",
    y = "Number of Training Customers"
  ) +
  theme(
    legend.position = "none"
  )

print(cluster_size_plot)

ggsave(
  file.path(
    kmeans_output,
    "KMeans-Cluster-Distribution.png"
  ),
  plot = cluster_size_plot,
  width = 9,
  height = 6,
  dpi = 300
)


# ============================================================
# 35. Cluster centroid heatmap
# ============================================================

centroid_data <- as_tibble(
  kmeans_model$centers
) %>%
  mutate(
    Cluster = factor(
      seq_len(nrow(kmeans_model$centers))
    )
  ) %>%
  pivot_longer(
    cols = -Cluster,
    names_to = "Feature",
    values_to = "Standardized_Value"
  )

centroid_plot <- ggplot(
  centroid_data,
  aes(
    x = Cluster,
    y = Feature,
    fill = Standardized_Value
  )
) +
  geom_tile(colour = "white") +
  geom_text(
    aes(
      label = round(
        Standardized_Value,
        2
      )
    ),
    size = 3
  ) +
  scale_fill_gradient2(
    low = "#2874A6",
    mid = "white",
    high = "#C0392B",
    midpoint = 0
  ) +
  labs(
    title = "Financial Characteristics of Customer Segments",
    x = "Cluster",
    y = "Financial Feature",
    fill = "Standardized\nCentroid"
  )

print(centroid_plot)

ggsave(
  file.path(
    kmeans_output,
    "KMeans-Centroid-Heatmap.png"
  ),
  plot = centroid_plot,
  width = 10,
  height = 8,
  dpi = 300
)


# ============================================================
# 36. Save K-means model
# ============================================================

saveRDS(
  list(
    model = kmeans_model,
    preprocessing = kmeans_data$recipe,
    pca = pca_model,
    best_k = best_cluster_k,
    training_clusters = training_clusters,
    testing_clusters = testing_clusters
  ),
  file.path(
    model_dir,
    "KMeans-Model.rds"
  )
)

write_csv(
  as_tibble(kmeans_model$centers) %>%
    mutate(
      Cluster = row_number(),
      .before = 1
    ),
  file.path(
    kmeans_output,
    "KMeans-Centroids.csv"
  )
)

message("K-means modelling completed.")


# ============================================================
# 37. Generate combined modelling results
# ============================================================

classification_comparison <- bind_rows(
  
  tree_metrics %>%
    mutate(
      Model = "Decision Tree",
      .before = 1
    ),
  
  knn_metrics %>%
    mutate(
      Model = "KNN",
      .before = 1
    )
)

print(classification_comparison)

write_csv(
  classification_comparison,
  "../outputs/Classification-Comparison.csv"
)


# ============================================================
# 38. Save evaluation data for phase 09
# ============================================================

saveRDS(
  list(
    
    decision_tree = list(
      actual = tree_data$test$Credit_Score,
      predicted = tree_predictions,
      probabilities = tree_probabilities,
      metrics = tree_metrics,
      confusion_matrix = tree_confusion_matrix,
      cv_results = tree_cv_results,
      tuning = tree_tuning,
      best_cp = best_cp
    ),
    
    knn = list(
      actual = knn_test_y,
      predicted = knn_predictions,
      probabilities = knn_probabilities,
      metrics = knn_metrics,
      confusion_matrix = knn_confusion_matrix,
      cv_results = knn_cv_results,
      tuning = knn_tuning,
      best_k = best_k
    ),
    
    kmeans = list(
      metrics = kmeans_metrics,
      tuning = cluster_tuning,
      profiles = cluster_profiles,
      assignments = cluster_assignments,
      centers = kmeans_model$centers,
      best_k = best_cluster_k
    )
  ),
  file.path(
    model_dir,
    "Model-Evaluation-Data.rds"
  )
)


# ============================================================
# 39. Final modelling summary
# ============================================================

cat("\n")
cat("========================================\n")
cat("ALL MODELLING PHASES COMPLETED\n")
cat("========================================\n")

cat(
  "Decision Tree optimal CP:",
  best_cp,
  "\n"
)

cat(
  "KNN optimal neighbours:",
  best_k,
  "\n"
)

cat(
  "K-means selected clusters:",
  best_cluster_k,
  "\n"
)

print(classification_comparison)

print(kmeans_metrics)

message("Proceed to 09_model_evaluation.R")
