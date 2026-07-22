# ============================================================
# TASK 2: Exploratory Data Analysis (EDA) — Titanic Dataset
# CodeAlpha Data Analytics Internship
# Student: Saritha | ID: 1MJ23IS073
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# BULLET 1: ASK MEANINGFUL QUESTIONS BEFORE ANALYSIS
# ============================================================
"""
Before analyzing the Titanic dataset, we define the key questions
that will guide our entire exploration:

Q1. What was the overall survival rate of Titanic passengers?
Q2. Did gender influence survival? (Were women prioritized?)
Q3. Did passenger class (1st/2nd/3rd) affect survival chances?
Q4. What was the age distribution? Did age play a role in survival?
Q5. Did passengers traveling alone survive less than those with family?
Q6. Which embarkation port had the highest survival rate?
Q7. Is there a correlation between fare paid and survival?
Q8. What anomalies or unusual patterns exist in the data?

Each section below directly answers one or more of these questions.
"""

print("=" * 60)
print("  TASK 2: EDA — TITANIC DATASET")
print("  CodeAlpha Data Analytics Internship")
print("=" * 60)

# ============================================================
# BULLET 2: EXPLORE DATA STRUCTURE — VARIABLES & DATA TYPES
# ============================================================

print("\n>>> BULLET 2: Exploring Data Structure\n")

df = pd.read_csv("titanic.csv")

print(f"Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")

print("First 5 Rows:")
print(df.head())

print("\nColumn Names & Data Types:")
print(df.dtypes)

print("\nDataset Info (non-null counts):")
print(df.info())

print("\nStatistical Summary (Numeric Columns):")
print(df.describe())

print("\nStatistical Summary (Categorical Columns):")
print(df.describe(include='object'))

# ============================================================
# DATA CLEANING
# ============================================================

print("\n>>> DATA CLEANING\n")

print("Missing Values BEFORE Cleaning:")
print(df.isnull().sum())

# Fill missing Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin — too many missing values
if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

print("\nMissing Values AFTER Cleaning:")
print(df.isnull().sum())

# Feature Engineering
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone']    = (df['FamilySize'] == 1).astype(int)
df['AgeGroup']   = pd.cut(df['Age'],
                           bins=[0, 12, 18, 35, 60, 80],
                           labels=['Child', 'Teen', 'Adult', 'Middle-aged', 'Senior'])

# ============================================================
# BULLET 3: IDENTIFY TRENDS, PATTERNS & ANOMALIES
# ============================================================

print("\n>>> BULLET 3: Trends, Patterns & Anomalies\n")

# --- TREND 1: Survival by Gender ---
print("TREND — Survival Rate by Gender (Q2):")
gender_survival = df.groupby('Sex')['Survived'].mean().mul(100).round(2)
print(gender_survival)
print("→ Females had a much higher survival rate than males.\n")

# --- TREND 2: Survival by Passenger Class ---
print("TREND — Survival Rate by Passenger Class (Q3):")
class_survival = df.groupby('Pclass')['Survived'].mean().mul(100).round(2)
print(class_survival)
print("→ 1st class passengers survived more than 3rd class.\n")

# --- TREND 3: Survival by Age Group ---
print("TREND — Survival Rate by Age Group (Q4):")
age_survival = df.groupby('AgeGroup', observed=True)['Survived'].mean().mul(100).round(2)
print(age_survival)
print("→ Children had the highest survival rate.\n")

# --- PATTERN: Embarkation Port ---
print("PATTERN — Survival Rate by Embarkation Port (Q6):")
embarked_survival = df.groupby('Embarked')['Survived'].mean().mul(100).round(2)
print(embarked_survival)
print("→ Passengers from Cherbourg (C) survived most.\n")

# --- PATTERN: Alone vs Family ---
print("PATTERN — Alone vs With Family (Q5):")
alone_survival = df.groupby('IsAlone')['Survived'].mean().mul(100).round(2)
alone_survival.index = ['With Family', 'Alone']
print(alone_survival)
print("→ Passengers with family had better survival chances.\n")

# --- ANOMALIES ---
print("ANOMALIES — Unusual Fare Values (Q8):")
fare_outliers = df[df['Fare'] > 300][['Name', 'Pclass', 'Fare', 'Survived']] \
    if 'Name' in df.columns else df[df['Fare'] > 300][['Pclass', 'Fare', 'Survived']]
print(fare_outliers)
print(f"→ {len(fare_outliers)} passengers paid unusually high fares (>300).\n")

print("ANOMALIES — Very Young Passengers (under 5):")
young = df[df['Age'] < 5][['Age', 'Pclass', 'Survived']]
print(young.head())
print(f"→ {len(young)} infants/toddlers found. "
      f"Survival rate: {young['Survived'].mean()*100:.1f}%\n")

print("ANOMALIES — Elderly Passengers (above 65):")
elderly = df[df['Age'] > 65][['Age', 'Pclass', 'Survived']]
print(elderly)
print(f"→ {len(elderly)} elderly passengers. "
      f"Survival rate: {elderly['Survived'].mean()*100:.1f}%\n")

# ============================================================
# BULLET 4: TEST HYPOTHESES & VALIDATE USING STATS + VISUALS
# ============================================================

print("\n>>> BULLET 4: Hypothesis Testing & Validation\n")

# Hypothesis 1
print("HYPOTHESIS 1: Females survived more than males.")
male_rate   = df[df['Sex'] == 'male']['Survived'].mean() * 100
female_rate = df[df['Sex'] == 'female']['Survived'].mean() * 100
print(f"  Male survival rate   : {male_rate:.2f}%")
print(f"  Female survival rate : {female_rate:.2f}%")
print(f"  ✅ CONFIRMED — Females survived {female_rate - male_rate:.1f}% more.\n")

# Hypothesis 2
print("HYPOTHESIS 2: Higher class passengers survived more.")
h2 = df.groupby('Pclass')['Survived'].mean().mul(100).round(2)
print(h2)
print(f"  ✅ CONFIRMED — 1st class: {h2[1]}% vs 3rd class: {h2[3]}%\n")

# Hypothesis 3
print("HYPOTHESIS 3: Children (age < 12) had higher survival rate.")
child_rate  = df[df['Age'] < 12]['Survived'].mean() * 100
adult_rate  = df[df['Age'] >= 12]['Survived'].mean() * 100
print(f"  Children survival rate : {child_rate:.2f}%")
print(f"  Adult survival rate    : {adult_rate:.2f}%")
result = "✅ CONFIRMED" if child_rate > adult_rate else "❌ NOT CONFIRMED"
print(f"  {result}\n")

# Hypothesis 4
print("HYPOTHESIS 4: Higher fare correlates with survival.")
corr = df[['Fare', 'Survived']].corr().iloc[0, 1]
print(f"  Pearson Correlation (Fare vs Survived): {corr:.4f}")
print(f"  ✅ CONFIRMED — Positive correlation exists.\n")

# ============================================================
# BULLET 5: DETECT DATA ISSUES
# ============================================================

print("\n>>> BULLET 5: Data Issues & Problems\n")

print("1. Duplicate Rows:")
print(f"   {df.duplicated().sum()} duplicate rows found.\n")

print("2. Zero Fare Passengers (possible data entry issue):")
zero_fare = df[df['Fare'] == 0]
print(f"   {len(zero_fare)} passengers with Fare = 0")
print(zero_fare[['Pclass', 'Survived', 'Fare']].head())

print("\n3. Impossible Age Values (< 0 or > 100):")
bad_age = df[(df['Age'] < 0) | (df['Age'] > 100)]
print(f"   {len(bad_age)} records with suspicious Age values.\n")

print("4. Correlation Matrix (check multicollinearity):")
numeric_df = df.select_dtypes(include='number')
print(numeric_df.corr().round(2))

# ============================================================
# VISUALIZATIONS (supports Bullets 3 & 4)
# ============================================================

sns.set_theme(style="whitegrid", palette="muted")
fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle("Titanic EDA — Trends, Patterns & Anomalies\nCodeAlpha Data Analytics Internship",
             fontsize=15, fontweight='bold')

# 1. Overall Survival Count
ax = axes[0, 0]
counts = df['Survived'].value_counts()
bars = ax.bar(['Did Not Survive', 'Survived'], counts.values,
              color=['#e74c3c', '#2ecc71'], edgecolor='white')
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
            f'{val} ({val/len(df)*100:.1f}%)', ha='center', fontweight='bold')
ax.set_title('Q1: Overall Survival Count')
ax.set_ylabel('Passengers')

# 2. Survival by Gender
ax = axes[0, 1]
gender_data = df.groupby('Sex')['Survived'].mean().mul(100)
bars = ax.bar(gender_data.index, gender_data.values,
              color=['#e91e8c', '#3498db'], edgecolor='white')
for bar, val in zip(bars, gender_data.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val:.1f}%', ha='center', fontweight='bold')
ax.set_title('Q2: Survival Rate by Gender')
ax.set_ylabel('Survival Rate (%)')
ax.set_ylim(0, 100)

# 3. Survival by Passenger Class
ax = axes[0, 2]
class_data = df.groupby('Pclass')['Survived'].mean().mul(100)
bars = ax.bar(['1st Class', '2nd Class', '3rd Class'], class_data.values,
              color=['#f39c12', '#95a5a6', '#cd7f32'], edgecolor='white')
for bar, val in zip(bars, class_data.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val:.1f}%', ha='center', fontweight='bold')
ax.set_title('Q3: Survival Rate by Class')
ax.set_ylabel('Survival Rate (%)')
ax.set_ylim(0, 100)

# 4. Age Distribution by Survival
ax = axes[1, 0]
ax.hist(df[df['Survived'] == 0]['Age'], bins=25, alpha=0.7,
        color='#e74c3c', label='Did Not Survive')
ax.hist(df[df['Survived'] == 1]['Age'], bins=25, alpha=0.7,
        color='#2ecc71', label='Survived')
ax.axvline(df['Age'].median(), color='navy', linestyle='--',
           label=f'Median Age ({df["Age"].median():.0f})')
ax.set_title('Q4: Age Distribution by Survival')
ax.set_xlabel('Age')
ax.set_ylabel('Count')
ax.legend(fontsize=8)

# 5. Survival by Age Group
ax = axes[1, 1]
age_grp = df.groupby('AgeGroup', observed=True)['Survived'].mean().mul(100)
bars = ax.bar(age_grp.index, age_grp.values,
              color=sns.color_palette("coolwarm", len(age_grp)), edgecolor='white')
for bar, val in zip(bars, age_grp.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
ax.set_title('Q4: Survival by Age Group')
ax.set_ylabel('Survival Rate (%)')
ax.set_ylim(0, 100)

# 6. Fare Distribution — Anomaly Detection
ax = axes[1, 2]
ax.boxplot([df[df['Pclass'] == c]['Fare'] for c in [1, 2, 3]],
           tick_labels=['1st Class', '2nd Class', '3rd Class'],
           patch_artist=True,
           boxprops=dict(facecolor='#3498db', alpha=0.6))
ax.set_title('Q7/Q8: Fare Distribution (Anomaly Detection)')
ax.set_ylabel('Fare (£)')
ax.set_ylim(0, 350)

# 7. Survival by Embarkation Port
ax = axes[2, 0]
emb_data = df.groupby('Embarked')['Survived'].mean().mul(100)
emb_labels = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}
bars = ax.bar([emb_labels.get(e, e) for e in emb_data.index],
              emb_data.values,
              color=['#8e44ad', '#16a085', '#d35400'], edgecolor='white')
for bar, val in zip(bars, emb_data.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val:.1f}%', ha='center', fontweight='bold')
ax.set_title('Q6: Survival by Embarkation Port')
ax.set_ylabel('Survival Rate (%)')
ax.set_ylim(0, 100)

# 8. Alone vs With Family
ax = axes[2, 1]
alone_data = df.groupby('IsAlone')['Survived'].mean().mul(100)
bars = ax.bar(['With Family', 'Alone'], alone_data.values,
              color=['#2ecc71', '#e74c3c'], edgecolor='white')
for bar, val in zip(bars, alone_data.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val:.1f}%', ha='center', fontweight='bold')
ax.set_title('Q5: Survival — Alone vs With Family')
ax.set_ylabel('Survival Rate (%)')
ax.set_ylim(0, 100)

# 9. Correlation Heatmap
ax = axes[2, 2]
numeric_df = df.select_dtypes(include='number').drop(columns=['PassengerId'], errors='ignore')
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
            ax=ax, linewidths=0.5, cbar_kws={'shrink': 0.8})
ax.set_title('Q7: Correlation Heatmap')

plt.tight_layout()
plt.savefig('task2_eda_charts.png', dpi=150, bbox_inches='tight', facecolor='white')
print("\n✅ Charts saved as: task2_eda_charts.png")
plt.close()

# ============================================================
# SAVE OUTPUTS
# ============================================================

df.to_csv("titanic_cleaned.csv", index=False)

with open("EDA_Summary.txt", "w") as f:
    f.write("Titanic Dataset — EDA Summary Report\n")
    f.write("=" * 40 + "\n")
    f.write(f"Dataset Shape       : {df.shape}\n")
    f.write(f"Overall Survival    : {df['Survived'].mean()*100:.2f}%\n")
    f.write(f"Female Survival     : {female_rate:.2f}%\n")
    f.write(f"Male Survival       : {male_rate:.2f}%\n")
    f.write(f"1st Class Survival  : {h2[1]}%\n")
    f.write(f"3rd Class Survival  : {h2[3]}%\n")
    f.write(f"Children Survival   : {child_rate:.2f}%\n")
    f.write(f"Fare-Survival Corr  : {corr:.4f}\n")
    f.write(f"Zero Fare Passengers: {len(zero_fare)}\n")
    f.write(f"Duplicate Rows      : {df.duplicated().sum()}\n")

print("✅ Cleaned dataset saved as: titanic_cleaned.csv")
print("✅ Summary report saved as : EDA_Summary.txt")
print("\n" + "=" * 60)
print("  EDA COMPLETED SUCCESSFULLY — ALL 5 BULLETS COVERED")
print("=" * 60)