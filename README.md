About the Project:

This project is about analyzing student marks using Python. The dataset contains marks for four subjects: Math, English, Science, and Social.

The original dataset has a few problems such as missing marks, invalid values, negative marks, and duplicate records. The project cleans these problems and then analyzes the students' performance.

Features implemented:


Cleaned the student marks data
Removed duplicate records
Handled missing and invalid marks
Corrected marks that were outside the 0–100 range
Calculated total and average marks
Calculated percentage
Counted the number of subjects each student passed
Assigned grades
Ranked the students based on their average marks
Compared the average marks of each subject
Created a bar chart for subject-wise performance
Checked for outliers using the IQR method

files:

marks_analysis/
│
├── data/
│   ├── student_msrks.csv
│   └── final_student_marks.csv
│
├── src/
│   └── main.py
│
└── README.md

Tools used:
Python
Pandas
NumPy
Matplotlib

how to run:
python src/main.py
