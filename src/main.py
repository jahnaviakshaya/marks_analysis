import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "student_marks.csv"



df = pd.read_csv(DATA_FILE)

print("Original Dataset:")
print(df)


print("\nData Types:")
print(df.dtypes)


print("\nMissing Values:")
print(df.isnull().sum())


print("\nNumber of Duplicate Records:")
print(df.duplicated().sum())

print("\nDataset Information:")
print(df.info())


#1  DATA CLEANING


clean_df = df.copy()

subjects = ["Math", "English", "Science", "Social"]


for subject in subjects:
    clean_df[subject] = pd.to_numeric(
        clean_df[subject],
        errors="coerce"
    )

print("\nAfter converting marks to numeric:")
print(clean_df)

for subject in subjects:
    clean_df.loc[
        (clean_df[subject] < 0) | (clean_df[subject] > 100),
        subject
    ] = np.nan

print("\nAfter handling invalid marks:")
print(clean_df)

# Remove duplicate records
clean_df = clean_df.drop_duplicates()

print("\nAfter removing duplicates:")
print(clean_df)

print("\nDuplicate count:")
print(clean_df.duplicated().sum())



#2  DATA CORRECTION



for subject in subjects:
    median_value = clean_df[subject].median()

    clean_df[subject] = clean_df[subject].fillna(median_value)

    print(
        f"{subject} missing values filled with median: "
        f"{median_value}"
    )

print("\nDataset after filling missing values:")
print(clean_df)

for subject in subjects:
    clean_df[subject] = clean_df[subject].round().astype(int)

print("\nCorrected Data Types:")
print(clean_df.dtypes)


print("\nChecking mark ranges:")

for subject in subjects:
    print(
        subject,
        "Min:", clean_df[subject].min(),
        "Max:", clean_df[subject].max()
    )

print("\nMissing values:")
print(clean_df[subjects].isnull().sum())

#3 FEATURE ENGINEERING



clean_df["Total_Marks"] = clean_df[subjects].sum(axis=1)


clean_df["Average_Marks"] = clean_df[subjects].mean(axis=1)


clean_df["Percentage"] = (
    clean_df["Total_Marks"] / (len(subjects) * 100)
) * 100

clean_df["Number_of_Subjects_Passed"] = (
    clean_df[subjects] >= 40
).sum(axis=1)

print("\nDataset after Feature Engineering:")
print(clean_df)

clean_df["Average_Marks"] = clean_df["Average_Marks"].round(2)
clean_df["Percentage"] = clean_df["Percentage"].round(2)

print("\nFeature Engineering Results:")
print(
    clean_df[
        [
            "Name",
            "Total_Marks",
            "Average_Marks",
            "Percentage",
            "Number_of_Subjects_Passed"
        ]
    ]
)

#4 CLASSIFICATION / CATEGORY ASSIGNMENT


def assign_grade(average):
    if average >= 85:
        return "A+"
    elif average >= 70:
        return "A"
    elif average >= 55:
        return "B"
    elif average >= 40:
        return "C"
    elif average >= 20:
        return "D"
    else:
        return "F"


clean_df["Grade"] = clean_df["Average_Marks"].apply(assign_grade)

print("\nStudent Grades:")
print(
    clean_df[
        ["Name", "Average_Marks", "Grade"]
    ]
)

#5 STUDENT RANKING

clean_df["Rank"] = clean_df["Average_Marks"].rank(
    ascending=False,
    method="min"
).astype(int)


clean_df = clean_df.sort_values("Rank")

print("\nStudent Rankings:")
print(
    clean_df[
        [
            "Rank",
            "Name",
            "Total_Marks",
            "Average_Marks",
            "Percentage",
            "Grade"
        ]
    ]
)

# Pass/Fail status
clean_df["Pass_Fail"] = np.where(
    clean_df["Number_of_Subjects_Passed"] == len(subjects),
    "Pass",
    "Fail"
)

print("\nPass/Fail Status:")
print(
    clean_df[
        [
            "Rank",
            "Name",
            "Number_of_Subjects_Passed",
            "Pass_Fail"
        ]
    ]
)

#6 HISTORICAL TREND/SUBJECT WISE ANALYSIS
subject_averages = clean_df[subjects].mean()

print("\nSubject-wise Average Marks:")
print(subject_averages)


# Find the subject with the highest average
best_subject = subject_averages.idxmax()
best_average = subject_averages.max()

print(f"\nBest Performing Subject: {best_subject}")

print(f"Average Marks: {best_average:.2f}")

# BAR CHART

plt.figure(figsize=(8, 5))

subject_averages.plot(
    kind="bar",
    color=["skyblue", "orange", "green", "purple"]
)

plt.title("Average Marks by Subject")
plt.xlabel("Subject")
plt.ylabel("Average Marks")
plt.ylim(0, 100)

plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

lowest_subject = subject_averages.idxmin()
lowest_average = subject_averages.min()

print(f"\nHighest Average: {best_subject} ({best_average:.2f})")
print(f"Lowest Average: {lowest_subject} ({lowest_average:.2f})")

#7 OUTLIER DETECTION 



print("\nOutlier Detection:")

for subject in subjects:

  
    Q1 = clean_df[subject].quantile(0.25)
    Q3 = clean_df[subject].quantile(0.75)

    IQR = Q3 - Q1

   
    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)

    
    outliers = clean_df[
        (clean_df[subject] < lower_bound) |
        (clean_df[subject] > upper_bound)
    ]

    print(f"\n{subject}:")
    print(f"Q1 = {Q1:.2f}")
    print(f"Q3 = {Q3:.2f}")
    print(f"IQR = {IQR:.2f}")
    print(f"Lower Bound = {lower_bound:.2f}")
    print(f"Upper Bound = {upper_bound:.2f}")

    if len(outliers) > 0:
        print("Outliers:")
        print(outliers[["Name", subject]])
    else:
        print("No outliers found.")


# Q8 - FINAL OUTPUT


final_columns = [
    "Name",
    "Math",
    "English",
    "Science",
    "Social",
    "Total_Marks",
    "Average_Marks",
    "Percentage",
    "Grade",
    "Rank",
    "Pass_Fail"
]

final_df = clean_df[final_columns]


print("final student performance report: ")


print(final_df.to_string(index=False))


output_file = BASE_DIR / "data" / "final_student_marks.csv"

final_df.to_csv(output_file, index=False)

print("\nFinal dataset saved to:")
print(output_file)