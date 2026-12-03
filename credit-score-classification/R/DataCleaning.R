library(tidyverse)
library(dplyr)

dataset <- read_csv("../data/raw/Credit-Score-Analysis.csv")

View(dataset)
summary(dataset)
glimpse(dataset)
colnames(dataset)

sum(duplicated(dataset))
colSums(is.na(dataset))

dataset <- dataset[!is.na(dataset$Credit_Score), ]
View(dataset)
colSums(is.na(dataset))

dataset %>%
  summarise(
    unique_customers = n_distinct(Customer_ID),
    unique_ages = n_distinct(Age),
    unique_CustomerAges = n_distinct(paste(Customer_ID, Age))
  )

dataset <- dataset %>%
  group_by(Customer_ID) %>%
  mutate(
    Age = names(which.max(table(Age)))
  ) %>%
  ungroup()

dataset %>%
  summarise(
    unique_customers = n_distinct(Customer_ID),
    unique_ages = n_distinct(Age),
    unique_CustomerAges = n_distinct(paste(Customer_ID, Age))
  )
unique(dataset$Age)

dataset <- dataset %>%
  mutate(Age = case_when(
    Age == "41_" ~ "41",
    Age == "44_" ~ "44",
    TRUE ~ Age
  ))
unique(dataset$Age)

table(dataset$Age)

dataset$Age <- as.numeric(dataset$Age)

dataset <- dataset %>%
  mutate(
    Annual_Income = parse_number(as.character(Annual_Income))
  )


dataset <- dataset %>%
  mutate(
    Occupation = na_if(Occupation, "_______")
  ) %>%
  group_by(Customer_ID) %>%
  mutate(
    Occupation = {
      valid_occupation <- Occupation[!is.na(Occupation)]
      
      if (length(valid_occupation) == 0) {
        NA_character_
      } else {
        names(which.max(table(valid_occupation)))
      }
    }
  ) %>%
  ungroup()

dataset <- dataset %>%
  mutate(
    Occupation = na_if(Occupation, "_______"),
    Annual_Income = parse_number(as.character(Annual_Income)),
    Monthly_Inhand_Salary = parse_number(
      as.character(Monthly_Inhand_Salary)
    )
  )

dataset <- dataset %>%
  group_by(Customer_ID) %>%
  mutate(
    Occupation = {
      valid <- Occupation[!is.na(Occupation)]
      
      if (length(valid) == 0) {
        NA_character_
      } else {
        names(which.max(table(valid)))
      }
    }
  ) %>%
  ungroup()

dataset <- dataset %>%
  group_by(Customer_ID) %>%
  mutate(
    Annual_Income = ifelse(
      is.na(Annual_Income),
      median(Annual_Income, na.rm = TRUE),
      Annual_Income
    )
  ) %>%
  ungroup()

dataset <- dataset %>%
  group_by(Occupation) %>%
  mutate(
    Annual_Income = ifelse(
      is.na(Annual_Income),
      median(Annual_Income, na.rm = TRUE),
      Annual_Income
    )
  ) %>%
  ungroup()

# Calculate occupation-specific salary ratios
salary_ratio <- dataset %>%
  filter(
    !is.na(Occupation),
    !is.na(Annual_Income),
    !is.na(Monthly_Inhand_Salary),
    Annual_Income > 0
  ) %>%
  group_by(Occupation) %>%
  summarise(
    ratio = median(
      Monthly_Inhand_Salary / Annual_Income,
      na.rm = TRUE
    ),
    .groups = "drop"
  )
dataset <- dataset %>%
  group_by(Customer_ID) %>%
  mutate(
    Monthly_Inhand_Salary = ifelse(
      is.na(Monthly_Inhand_Salary),
      median(Monthly_Inhand_Salary, na.rm = TRUE),
      Monthly_Inhand_Salary
    )
  ) %>%
  ungroup()

dataset <- dataset %>%
  left_join(salary_ratio, by = "Occupation") %>%
  mutate(
    Monthly_Inhand_Salary = ifelse(
      is.na(Monthly_Inhand_Salary) & !is.na(ratio),
      Annual_Income * ratio,
      Monthly_Inhand_Salary
    )
  ) %>%
  select(-ratio)

dataset <- dataset %>%
  group_by(Occupation) %>%
  mutate(
    Monthly_Inhand_Salary = ifelse(
      is.na(Monthly_Inhand_Salary),
      median(Monthly_Inhand_Salary, na.rm = TRUE),
      Monthly_Inhand_Salary
    )
  ) %>%
  ungroup()
