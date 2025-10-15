import pandas as pd
df = pd.read_csv(r'D:\DIT\Data sets\archive\student_exam_scores.csv')

print(df.head())

print(df.info())

print(df.describe())