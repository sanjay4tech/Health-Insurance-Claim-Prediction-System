# Exploratory Data Analysis (EDA) Report

This report summarizes the exploratory data analysis findings for the Medical Cost Personal Dataset.

## 1. Distribution of Key Variables

![Distributions](figures/distributions.png)

- **Age**: The age distribution is relatively uniform between 20 and 60, with a significant spike at age 18-19 (representing a high concentration of young adults).
- **BMI (Body Mass Index)**: Closely follows a normal (Gaussian) distribution, centered around **30.66**. A portion of the population falls into the obese category (BMI $\ge$ 30).
- **Charges**: Extremely right-skewed, showing that the majority of policyholders have low charges (under $15,000), while a smaller segment has very high charges (reaching up to $60,000+).

## 2. Categorical Analysis & Smoker Impact

![Smoking Impact](figures/smoker_impact.png)

Smoking is the single most dominant factor determining insurance charges:
- **Smokers**: Mean charges are **$32050.23** (Median: **$34456.35**).
- **Non-Smokers**: Mean charges are **$8434.27** (Median: **$7345.41**).
- On average, smokers are charged over **4.5x more** than non-smokers.

## 3. Correlation Heatmap

![Correlation Heatmap](figures/correlation_heatmap.png)

Key correlations with `charges`:
- **Smoker Status (`smoker_yes`)**: Has an extremely strong positive correlation of **0.79** with charges.
- **Age**: Moderately positively correlated (**0.30**), reflecting that older individuals have higher health risks and premiums.
- **BMI**: Weakly positively correlated overall (**0.20**), but this interaction is highly non-linear and dependent on smoking status.
- **Region and Sex**: Have negligible correlation with charges.

## 4. BMI vs. Charges (Non-linear Interaction)

![BMI vs Charges](figures/bmi_vs_charges.png)

Looking at the scatter plot, we observe three distinct groups:
1. **Low Spending Group (bottom tier)**: Consists almost entirely of non-smokers. Charges increase slowly and linearly with age, remaining mostly under $15,000.
2. **Medium Spending Group (middle tier)**: Consists of non-smokers with high BMI or minor health issues, and young/healthy smokers with low BMI (< 30).
3. **High Spending Group (top tier)**: Consists exclusively of smokers with **BMI $\ge$ 30 (Obese)**. Charges for this group start at $30,000 and go up to $60,000+. 

> [!IMPORTANT]
> **Key Insight**: There is a massive interaction effect between smoking and obesity. If a person is obese ($\ge 30$) and smokes, their charges jump drastically compared to smokers who are not obese or obese non-smokers. This justifies the inclusion of the interaction feature `smoker_bmi` (smoker * BMI) in our feature engineering.

## 5. Region-wise Analysis

![Region Analysis](figures/region_analysis.png)

- Distribution of charges is relatively uniform across all four regions (northeast, northwest, southeast, southwest).
- The southeast region has a slightly higher average BMI and a marginally higher count of smokers, which slightly elevates its overall average charge, but region itself has minor predictive power.
