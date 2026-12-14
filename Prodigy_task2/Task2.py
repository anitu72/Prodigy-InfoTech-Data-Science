import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("train.csv")

print("First 5 rows:")
print(df.head())
print("\nDataset Information:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nStatistical Summary:")
print(df.describe())


df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop('Cabin', axis=1)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset:")
print(df.head())


survival = df.groupby('Sex')['Survived'].mean() * 100

print("\nSurvival Percentage by Gender:")
print(survival)


plt.figure(figsize=(7, 5))
plt.bar(survival.index, survival.values)

plt.xlabel("Gender")
plt.ylabel("Survival Percentage")
plt.title("Survival Percentage by Gender")

plt.tight_layout()
plt.savefig("gender_survival.png", dpi=300)
plt.show()


class_survival = df.groupby('Pclass')['Survived'].mean() * 100

print("\nSurvival Percentage by Passenger Class:")
print(class_survival)

plt.figure(figsize=(7, 5))
plt.bar(class_survival.index, class_survival.values)

plt.xlabel("Passenger Class")
plt.ylabel("Survival Percentage")
plt.title("Survival Percentage by Passenger Class")

plt.xticks([1, 2, 3], ['1st Class', '2nd Class', '3rd Class'])

plt.tight_layout()
plt.savefig("class_survival.png", dpi=300)
plt.show()


class_survival = df.groupby('Pclass')['Survived'].mean() * 100

print("\nSurvival Percentage by Passenger Class:")
print(class_survival)

plt.figure(figsize=(8, 5))
class_survival.plot(kind='bar')

plt.title('Survival Percentage by Passenger Class')
plt.xlabel('Passenger Class')
plt.ylabel('Survival Percentage')
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig('class_survival.png')
plt.show()


df['AgeGroup'] = pd.cut(
    df['Age'],
    bins=[0, 12, 18, 35, 60, 100],
    labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']
)

age_survival = df.groupby('AgeGroup', observed=False)['Survived'].mean() * 100

print("\nSurvival Percentage by Age Group:")
print(age_survival)

plt.figure(figsize=(8, 5))
age_survival.plot(kind='bar')

plt.title('Survival Percentage by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Survival Percentage')
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig('age_survival.png')
plt.show()


import numpy as np

corr = df[['Survived', 'Pclass', 'Age', 'SibSp',
           'Parch', 'Fare']].corr()

plt.figure(figsize=(8, 6))

plt.imshow(corr, cmap='coolwarm', interpolation='nearest')
plt.colorbar()

plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)

for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, round(corr.iloc[i, j], 2),
                 ha='center', va='center')

plt.title('Correlation Heatmap')
plt.tight_layout()

plt.savefig('correlation_heatmap.png')
plt.show()




