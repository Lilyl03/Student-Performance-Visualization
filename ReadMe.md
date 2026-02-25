# Student Performance Data Visualization

This project explores the **Student Performance dataset**, a survey of secondary school students in a math course.  
It uses Python and popular data science libraries to visualize distributions, detect anomalies, and analyze relationships between demographic, social, and academic features.

---

## 🔹 Features
-
-
---

## 🔹 Setup Instructions

### 1. Install Miniconda
Download and install [Miniconda](https://docs.conda.io/en/latest/miniconda.html).  
By default, it installs into `C:\Users\<YourUser>\miniconda3` on Windows.

### 2. Create Environment
From the project root, run:

```bash
conda env create -f environment.yml
conda activate student_perf_env
```

### 3. Run Notebook
Launch Jupyter and open the notebook:
```bash
jupyter notebook notebooks/student_performance.ipynb
```
 

### Requirements
The project depends on the following packages:
- jupyter
- matplotlib
- pandas
- seaborn
- numpy
- missingno
- kagglehub

### Project Structure
student-performance-project/  
│  
├── notebooks/  
│   └── student_performance.ipynb   # main analysis notebook  
│  
├── requirements/  
│   └── requirements.txt            # dependencies  
└── .gitignore                      