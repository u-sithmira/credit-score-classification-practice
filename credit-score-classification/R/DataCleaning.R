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
  summarise(
    Age = names(which.max(table(Age))),
    .groups = "drop"
  )

dataset %>%
  summarise(
    unique_customers = n_distinct(Customer_ID),
    unique_ages = n_distinct(Age),
    unique_CustomerAges = n_distinct(paste(Customer_ID, Age))
  )
unique(dataset$Age)
