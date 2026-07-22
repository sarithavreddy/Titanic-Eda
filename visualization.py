# ============================================================
# TASK 3: Data Visualization — Titanic Dataset
# CodeAlpha Data Analytics Internship
# Student: Saritha | ID: 1MJ23IS073
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD & PREPARE DATA
# ============================================================

df = pd.read_csv("titanic.csv")

df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

df['FamilySize']     = df['SibSp'] + df['Parch'] + 1
df['IsAlone']        = df['FamilySize'].apply(lambda x: 'Alone' if x == 1 else 'With Family')
df['AgeGroup']       = pd.cut(df['Age'],
                               bins=[0, 12, 18, 35, 60, 80],
                               labels=['Child', 'Teen', 'Adult', 'Middle-aged', 'Senior'])
df['Survived_Label'] = df['Survived'].map({1: 'Survived', 0: 'Did Not Survive'})
df['Pclass_Label']   = df['Pclass'].map({1: '1st Class', 2: '2nd Class', 3: '3rd Class'})

print(f"Dataset loaded successfully! Shape: {df.shape}")

# ============================================================
# 2. STYLE SETUP
# ============================================================

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    'font.family'      : 'DejaVu Sans',
    'axes.titlesize'   : 12,
    'axes.titleweight' : 'bold',
    'axes.labelsize'   : 10,
    'xtick.labelsize'  : 9,
    'ytick.labelsize'  : 9,
})

C_SURVIVE     = '#2ecc71'
C_NOT_SURVIVE = '#e74c3c'
C_MALE        = '#3498db'
C_FEMALE      = '#e91e8c'

# ============================================================
# 3. CREATE DASHBOARD
# ============================================================

fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor('#f8f9fa')

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

fig.suptitle(
    "🚢  The Titanic Story — Who Survived and Why?\n"
    "CodeAlpha Data Analytics Internship",
    fontsize=16, fontweight='bold', y=1.01, color='#2c3e50'
)

# Chart 1: Overall Survival
ax1 = fig.add_subplot(gs[0, 0])
counts = df['Survived'].value_counts()
wedges, texts, autotexts = ax1.pie(
    counts.values,
    labels=['Did Not Survive', 'Survived'],
    autopct='%1.1f%%',
    colors=[C_NOT_SURVIVE, C_SURVIVE],
    startangle=140,
    wedgeprops=dict(edgecolor='white', linewidth=2),
    textprops=dict(fontsize=9)
)
for at in autotexts:
    at.set_fontweight('bold')
    at.set_fontsize(11)
ax1.set_title('① Overall Survival Rate')

# Chart 2: Survival by Gender
ax2 = fig.add_subplot(gs[0, 1])
gender_data = df.groupby('Sex')['Survived'].mean().mul(100)
bars = ax2.bar(gender_data.index, gender_data.values,
               color=[C_FEMALE, C_MALE], edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, gender_data.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
             f'{val:.1f}%', ha='center', fontweight='bold', fontsize=11)
ax2.set_title('② Survival Rate by Gender')
ax2.set_ylabel('Survival Rate (%)')
ax2.set_ylim(0, 105)
ax2.set_xticklabels(['Female', 'Male'])

# Chart 3: Survival by Passenger Class
ax3 = fig.add_subplot(gs[0, 2])
class_data  = df.groupby('Pclass_Label')['Survived'].mean().mul(100)
colors_class = ['#f1c40f', '#95a5a6', '#cd7f32']
bars = ax3.bar(class_data.index, class_data.values,
               color=colors_class, edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, class_data.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
             f'{val:.1f}%', ha='center', fontweight='bold', fontsize=11)
ax3.set_title('③ Survival Rate by Passenger Class')
ax3.set_ylabel('Survival Rate (%)')
ax3.set_ylim(0, 105)

# Chart 4: Age Distribution
ax4 = fig.add_subplot(gs[1, 0])
ax4.hist(df[df['Survived'] == 0]['Age'], bins=25, alpha=0.75,
         color=C_NOT_SURVIVE, label='Did Not Survive', edgecolor='white')
ax4.hist(df[df['Survived'] == 1]['Age'], bins=25, alpha=0.75,
         color=C_SURVIVE, label='Survived', edgecolor='white')
ax4.axvline(df['Age'].median(), color='navy', linestyle='--', linewidth=1.5,
            label=f'Median Age ({df["Age"].median():.0f})')
ax4.set_title('④ Age Distribution by Survival')
ax4.set_xlabel('Age (years)')
ax4.set_ylabel('Number of Passengers')
ax4.legend(fontsize=8)

# Chart 5: Survival by Age Group
ax5 = fig.add_subplot(gs[1, 1])
age_grp = df.groupby('AgeGroup', observed=True)['Survived'].mean().mul(100)
palette  = sns.color_palette("coolwarm", len(age_grp))
bars = ax5.bar(age_grp.index, age_grp.values, color=palette,
               edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, age_grp.values):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
             f'{val:.1f}%', ha='center', fontsize=9, fontweight='bold')
ax5.set_title('⑤ Survival Rate by Age Group')
ax5.set_ylabel('Survival Rate (%)')
ax5.set_ylim(0, 105)
ax5.tick_params(axis='x', rotation=15)

# Chart 6: Heatmap Gender x Class
ax6 = fig.add_subplot(gs[1, 2])
pivot = df.pivot_table(values='Survived', index='Sex',
                        columns='Pclass_Label', aggfunc='mean') * 100
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn', ax=ax6,
            linewidths=0.8, cbar_kws={'label': 'Survival Rate (%)'},
            annot_kws={'fontsize': 11, 'fontweight': 'bold'})
ax6.set_title('⑥ Survival Heatmap — Gender × Class')
ax6.set_xlabel('Passenger Class')
ax6.set_ylabel('Gender')

# Chart 7: Survival by Embarkation Port
ax7 = fig.add_subplot(gs[2, 0])
emb_map  = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}
emb_data = df.groupby('Embarked')['Survived'].mean().mul(100)
emb_data.index = [emb_map[e] for e in emb_data.index]
bars = ax7.bar(emb_data.index, emb_data.values,
               color=['#8e44ad', '#16a085', '#e67e22'],
               edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, emb_data.values):
    ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
             f'{val:.1f}%', ha='center', fontweight='bold', fontsize=11)
ax7.set_title('⑦ Survival Rate by Embarkation Port')
ax7.set_ylabel('Survival Rate (%)')
ax7.set_ylim(0, 105)

# Chart 8: Family Size vs Survival
ax8 = fig.add_subplot(gs[2, 1])
fam_data = df.groupby('FamilySize')['Survived'].mean().mul(100)
ax8.bar(fam_data.index, fam_data.values,
        color='#1abc9c', edgecolor='white', alpha=0.8)
ax8.plot(fam_data.index, fam_data.values,
         color='#2c3e50', marker='o', linewidth=2, markersize=6)
ax8.set_title('⑧ Survival Rate by Family Size')
ax8.set_xlabel('Family Size (including self)')
ax8.set_ylabel('Survival Rate (%)')
ax8.set_ylim(0, 105)
ax8.set_xticks(range(1, int(df['FamilySize'].max()) + 1))

# Chart 9: Age vs Fare Scatter
ax9 = fig.add_subplot(gs[2, 2])
for survived, label, color in [(0, 'Did Not Survive', C_NOT_SURVIVE),
                                (1, 'Survived',        C_SURVIVE)]:
    subset = df[df['Survived'] == survived]
    ax9.scatter(subset['Age'], subset['Fare'], c=color, alpha=0.5,
                s=20, label=label, edgecolors='none')
ax9.set_title('⑨ Age vs Fare (colored by Survival)')
ax9.set_xlabel('Age (years)')
ax9.set_ylabel('Fare (£)')
ax9.set_ylim(0, 320)
ax9.legend(fontsize=8)

# ============================================================
# 4. SAVE OUTPUT
# ============================================================

plt.savefig('task3_titanic_dashboard.jpg', dpi=100,
            bbox_inches='tight', facecolor='#f8f9fa', 
            format='jpg')
plt.close()

print("Dashboard saved as: task3_titanic_dashboard.png")