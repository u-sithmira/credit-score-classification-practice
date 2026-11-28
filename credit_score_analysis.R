# =====================================================================
# PUSL2076 - Credit Score Classification & Customer Segmentation
# NOTE: This R script mirrors the analysis I actually ran in Python
# (R was not available in my sandbox). It has NOT been executed, so
# run it and fix any small package/version issues before submitting.
# Place train.csv in ./data/
# =====================================================================
library(tidyverse); library(janitor); library(caret); library(randomForest)
library(rpart); library(nnet); library(pROC); library(cluster); library(factoextra)
library(corrplot); library(stringr)

set.seed(42)
raw <- read_csv("data/train.csv", show_col_types = FALSE)

# ---------------- 1. DATA UNDERSTANDING --------------------------------
glimpse(raw); table(raw$Credit_Score)
colSums(is.na(raw)); sum(duplicated(raw))

# ---------------- 2. DATA PREPARATION ----------------------------------
num_txt <- c("Age","Annual_Income","Num_of_Loan","Num_of_Delayed_Payment",
             "Changed_Credit_Limit","Outstanding_Debt",
             "Amount_invested_monthly","Monthly_Balance")
mode_val <- function(x) { x <- x[!is.na(x)]; if (!length(x)) NA else names(sort(-table(x)))[1] }

df <- raw %>%
  mutate(across(all_of(num_txt), ~ suppressWarnings(as.numeric(str_remove_all(.x, "_")))),
         Occupation        = na_if(Occupation, "_______"),
         Credit_Mix        = na_if(Credit_Mix, "_"),
         Payment_Behaviour = na_if(Payment_Behaviour, "!@9#%8"),
         Month_No          = match(Month, month.name),
         Credit_History_Months = as.numeric(str_extract(Credit_History_Age, "^\\d+")) * 12 +
                                 as.numeric(str_extract(Credit_History_Age, "(?<=and )\\d+"))) %>%
  # impossible values -> NA
  mutate(Age = if_else(Age < 14 | Age > 100, NA_real_, Age),
         Num_Bank_Accounts = if_else(Num_Bank_Accounts > 20, NA_real_, as.numeric(Num_Bank_Accounts)),
         Num_Credit_Card   = if_else(Num_Credit_Card > 20, NA_real_, as.numeric(Num_Credit_Card)),
         Interest_Rate     = if_else(Interest_Rate > 40, NA_real_, as.numeric(Interest_Rate)),
         Num_of_Loan       = if_else(Num_of_Loan < 0 | Num_of_Loan > 12, NA_real_, Num_of_Loan),
         Num_of_Delayed_Payment = if_else(Num_of_Delayed_Payment < 0 | Num_of_Delayed_Payment > 40, NA_real_, Num_of_Delayed_Payment),
         Num_Credit_Inquiries   = if_else(Num_Credit_Inquiries > 30, NA_real_, Num_Credit_Inquiries),
         Total_EMI_per_month    = if_else(Total_EMI_per_month > 5000, NA_real_, Total_EMI_per_month),
         Annual_Income          = if_else(Annual_Income > 200000, NA_real_, Annual_Income),
         Amount_invested_monthly = if_else(Amount_invested_monthly > 5000, NA_real_, Amount_invested_monthly)) %>%
  arrange(Customer_ID, Month_No) %>%
  group_by(Customer_ID) %>%
  # static attributes -> customer mode; varying ones -> customer median
  mutate(across(c(Age, Annual_Income, Monthly_Inhand_Salary, Num_Bank_Accounts, Num_Credit_Card,
                  Interest_Rate, Num_of_Loan, Outstanding_Debt, Total_EMI_per_month),
                ~ coalesce(.x, as.numeric(mode_val(.x)))),
         across(c(Num_of_Delayed_Payment, Changed_Credit_Limit, Num_Credit_Inquiries,
                  Amount_invested_monthly, Monthly_Balance),
                ~ coalesce(.x, median(.x, na.rm = TRUE))),
         across(c(Occupation, Credit_Mix, Payment_Behaviour), ~ coalesce(.x, mode_val(.x))),
         Credit_History_Months = {
           base <- Credit_History_Months - (Month_No - 1)
           coalesce(base, median(base, na.rm = TRUE)) + (Month_No - 1)
         }) %>%
  ungroup() %>%
  mutate(Type_of_Loan = replace_na(Type_of_Loan, "No Loan"),
         Monthly_Inhand_Salary = coalesce(Monthly_Inhand_Salary, Annual_Income / 12 * 0.85))

# ---------------- 3. FEATURE ENGINEERING -------------------------------
df <- df %>% mutate(
  Debt_to_Income = Outstanding_Debt / Annual_Income,
  EMI_to_Salary  = Total_EMI_per_month / Monthly_Inhand_Salary,
  Invest_Ratio   = Amount_invested_monthly / Monthly_Inhand_Salary,
  Balance_Ratio  = Monthly_Balance / Monthly_Inhand_Salary,
  Num_Loan_Types = if_else(Type_of_Loan == "No Loan", 0L,
                           str_count(Type_of_Loan, ",") + 1L),
  Spend_Level  = replace_na(word(Payment_Behaviour, 1, sep = "_"), "Unknown"),
  Payment_Size = replace_na(word(Payment_Behaviour, 3, sep = "_"), "Unknown"),
  Credit_Score = factor(Credit_Score, levels = c("Poor","Standard","Good")),
  across(c(Occupation, Credit_Mix, Payment_of_Min_Amount), ~ factor(replace_na(.x, "Unknown"))),
  across(c(Spend_Level, Payment_Size), factor))

# ---------------- 4. EDA & VISUALISATION -------------------------------
cols <- c(Poor = "#d95f5f", Standard = "#e8b64c", Good = "#4c9f70")
ggplot(df, aes(Credit_Score, fill = Credit_Score)) + geom_bar() +
  scale_fill_manual(values = cols) + labs(title = "Class balance") + theme_minimal()

df %>% select(Credit_Score, Interest_Rate, Delay_from_due_date, Num_Credit_Inquiries,
              Outstanding_Debt, Credit_History_Months, Credit_Utilization_Ratio) %>%
  pivot_longer(-Credit_Score) %>%
  ggplot(aes(Credit_Score, value, fill = Credit_Score)) + geom_boxplot(outlier.shape = NA) +
  facet_wrap(~name, scales = "free_y") + scale_fill_manual(values = cols) + theme_minimal()

ggplot(df, aes(Credit_Mix, fill = Credit_Score)) + geom_bar(position = "fill") +
  scale_fill_manual(values = cols) + labs(y = "Share") + theme_minimal()

num_vars <- df %>% select(where(is.numeric), -Month_No) %>% mutate(y = as.numeric(Credit_Score))
corrplot(cor(num_vars), method = "color", tl.cex = .6)

# ---------------- 5. MODELLING: CLASSIFICATION -------------------------
model_df <- df %>% select(Customer_ID, Credit_Score, where(is.numeric), -Month_No,
                          Occupation, Credit_Mix, Payment_of_Min_Amount, Spend_Level, Payment_Size)
# split BY CUSTOMER so one person's 8 months never appear in both train and test
ids <- unique(model_df$Customer_ID)
train_ids <- sample(ids, floor(0.8 * length(ids)))
train <- model_df %>% filter(Customer_ID %in% train_ids) %>% select(-Customer_ID)
test  <- model_df %>% filter(!Customer_ID %in% train_ids) %>% select(-Customer_ID)

metrics <- function(pred, prob, truth) {
  cm <- confusionMatrix(pred, truth)
  list(cm = cm, auc = as.numeric(multiclass.roc(truth, prob)$auc))
}

# (a) multinomial logistic regression (scaled)
pp <- preProcess(train, method = c("center","scale"))
lr <- multinom(Credit_Score ~ ., data = predict(pp, train), maxit = 300, trace = FALSE)
lr_res <- metrics(predict(lr, predict(pp, test)), predict(lr, predict(pp, test), "prob"), test$Credit_Score)

# (b) decision tree
dt <- rpart(Credit_Score ~ ., data = train, control = rpart.control(maxdepth = 8, cp = 0.001))
dt_res <- metrics(predict(dt, test, "class"), predict(dt, test, "prob"), test$Credit_Score)

# (c) random forest with tuning (customer-agnostic CV on the training part)
ctrl <- trainControl(method = "cv", number = 3, classProbs = TRUE)
rf <- train(Credit_Score ~ ., data = train, method = "rf", trControl = ctrl,
            tuneGrid = expand.grid(mtry = c(5, 8, 12)), ntree = 100)
rf_res <- metrics(predict(rf, test), predict(rf, test, type = "prob"), test$Credit_Score)

lr_res$cm; dt_res$cm; rf_res$cm            # accuracy, per-class precision/recall
c(LR = lr_res$auc, DT = dt_res$auc, RF = rf_res$auc)
varImp(rf)                                  # feature importance
plot(varImp(rf), top = 12)

# ---------------- 6. MODELLING: CLUSTERING ----------------------------
cust <- df %>% group_by(Customer_ID) %>%
  summarise(Income = first(Annual_Income), Debt = mean(Outstanding_Debt),
            Util = mean(Credit_Utilization_Ratio), Delay = mean(Delay_from_due_date),
            Inq = mean(Num_Credit_Inquiries), Rate = first(Interest_Rate),
            Hist = mean(Credit_History_Months), Score = mean(as.numeric(Credit_Score)))
Z <- scale(cust %>% select(-Customer_ID, -Score))
fviz_nbclust(Z, kmeans, method = "wss"); fviz_nbclust(Z, kmeans, method = "silhouette")
km <- kmeans(Z, centers = 2, nstart = 25)
cust$Cluster <- km$cluster
cust %>% group_by(Cluster) %>% summarise(across(-Customer_ID, mean), N = n())
