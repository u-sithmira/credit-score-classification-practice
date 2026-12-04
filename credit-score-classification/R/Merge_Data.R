library(tidyverse)
library(dplyr)

getwd()
current <- rstudioapi::getActiveDocumentContext()$path
setwd(current)
rm(current)

dataTest <- read_csv("../data/raw/test.csv")
dataTrain <- read_csv("../data/raw/train.csv")

merged <- bind_rows(dataTrain, dataTest)

rm(dataTrain, dataTest)

View(merged)
summary(merged)
glimpse(merged)

colnames(merged)
sum(duplicated(merged))
colSums(is.na(merged))

table(merged$Credit_Score)

write.csv(merged, "../data/raw/Credit-Score-Analysis.csv", row.names = FALSE)
rm(merged)


