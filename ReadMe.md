# Student Performance Dashboard

A comprehensive dashboard for analyzing student performance data from Portuguese secondary school students in mathematics.

## About The Project

This dashboard visualizes key insights from the Student Performance dataset, exploring relationships between academic performance, demographic factors, study habits, and social behaviors. The analysis helps identify patterns that influence student success.

## Dataset

The dataset contains information about:
- Student grades (G1, G2, G3)
- Demographic data (age, sex, address)
- Study habits (study time, failures, absences)
- Social factors (going out, family relationships)
- Parental education levels
- School information

## Dashboard Structure

The dashboard has three main pages:

### Page 1: Overview
- Key performance indicators (average grade, pass rate, student count, no failure rate)
- Grade progression scatter plot
- Impact of past failures on performance
- Study time effect on final grades

### Page 2: Grades and Study Habits
- Grade progression analysis
- Feature correlation with final grade
- Detailed failure impact visualization
- Study time distribution analysis

### Page 3: Social and Family Factors
- Mother's education impact on grades
- Social activity vs academic performance
- School type comparison

## Interactive Features

The dashboard includes:
- Gender filter (All, Female, Male)
- School filter (GP, MS, or both)
- Age range slider
- Minimum absences slider
- Study time filter
- Apply filters button
- Real-time filter summary

## Setup Instructions

### Prerequisites

Make sure you have Miniconda or Anaconda installed on your system.

## Installation Steps

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd student-performance-project
 ```

### 2. Create the conda environment

```bash
conda env create -f environment.yml
```

### 3. Activate the environment

```bash
conda activate student_perf_env
```

### 4. Run the dashboard

```bash
python app.py
```

### 5. Open your browser and go to
 <a href="http://localhost:8050" target="_blank">http://localhost:8050</a>

## Dependencies
The project requires these Python packages:

- dash (version 2.0+)
- dash-bootstrap-components
- plotly
- pandas
- numpy
- kagglehub
- jupyter (for notebooks)

### File Structure
student-performance-project/
│       
├── app.py                    # Main dashboard application      
├── environment.yml           # Conda environment configuration      
├── requirements.txt          # Python dependencies      
│       
├── notebooks/       
│   ├── student_performance_eda.ipynb     
│   ├── student_performance_insights.ipynb     
│   └── student_performance_dashboard_notes.ipynb              
│                    
├── data/                                                                 
│   └── student_data.csv      # Dataset (auto-downloaded on first run)                          
│                                              
└── README.md                 # This file                            
