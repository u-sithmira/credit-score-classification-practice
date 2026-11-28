library(tidyverse)
library(dplyr)

dataTest <- read_csv("credit-score-classification\\data\\raw\\test.csv")
dataTrain <- read_csv("credit-score-classification\\data\\raw\\train.csv")

merged <- bind_rows(dataTrain, dataTest)

View(merged)
summary(merged)
glimpse(merged)

colnames(merged)
sum(duplicated(merged))
colSums(is.na(merged))

table(merged$Credit_Score)
