# Air Quality Index (AQI) Analysis

# About the Project

The Air Quality Index (AQI) Analysis project focuses on exploring air quality data and understanding pollution levels across different cities. The project uses Python to analyze air pollution data and presents the results through an interactive Streamlit dashboard.

The dashboard helps users explore AQI values, compare cities, visualize pollutant levels, and view patterns in the dataset. It also includes a basic prediction feature to estimate AQI using available pollutant information.

The main aim of this project is to make air quality data easier to understand through data analysis and visualization.

## Project Objectives

* Analyze AQI values and pollutant levels.
* Explore air quality differences between cities.
* Visualize pollution data using charts and graphs.
* Identify relationships between pollutants and AQI.
* Display city-wise AQI rankings.
* Present the analysis through an interactive dashboard.
* Provide a basic AQI prediction feature.

## Technologies Used

* Pythonâ Programming language
* Pandas â Data loading and data manipulation
* NumPy â Numerical operations
* Matplotlib and Seabornâ Data visualization
* Streamli â Interactive web application
* Scikit-learn â Machine learning
* Pickle â Saving and loading the trained model

## Project Structure

The project contains the following files:

```text
AQI_Analysis/
â
âââ aqi.csv
âââ app.py
âââ ProjectINT375.py
âââ README.md
```

* `aqi.csv` â Dataset containing air quality information.
* `app.py` â Streamlit application used to display the dashboard.
* `ProjectINT375.py` â Python script for data analysis.
* `README.md` â Project documentation.

## Features

### 1. AQI Overview

The dashboard provides an overview of the air quality data. Users can explore important AQI information and get a general understanding of pollution levels.

### 2. Pollutant Analysis

Users can view charts related to pollutants available in the dataset. These visualizations help in understanding pollutant levels and comparing their values.

### 3. City Rankings

The dashboard allows users to compare cities based on their AQI values. This helps identify cities with relatively higher or lower pollution levels in the dataset.

### 4. Map Visualization

The map section displays geographic information available in the dataset. It helps users explore the distribution of air quality across different locations.

### 5. AQI Prediction

The project includes a basic machine learning prediction feature. Users can provide pollutant values and receive an estimated AQI based on the model used in the application.


## Dataset

The project uses the `aqi.csv` file as its dataset. It contains air quality information used for analysis, visualization, and prediction.

Before running the project, make sure that `aqi.csv` is present in the project folder. The dataset should contain the columns expected by the Python scripts and Streamlit application.

## Installation and Setup

Follow these steps to run the project on your computer.

### Step 1: Install Python

Install Python from the official website:

https://www.python.org/downloads/

During installation on Windows, select **Add Python to PATH** if the option is available.

Check whether Python is installed by opening Command Prompt or a terminal and running:

```bash
python --version
```

If this command does not work, try:

```bash
py --version
```

### Step 2: Download the Project

Clone the repository using Git:

```bash
git clone https://github.com/shivam-kr11/Shivam1435-AQI_Analysis-CSE375.git
```

Move into the project folder:

```bash
cd Shivam1435-AQI_Analysis-CSE375
```

Alternatively, download the repository as a ZIP file from GitHub and extract it.

### Step 3: Create a Virtual Environment

Creating a virtual environment helps keep the projectâs Python packages separate from other projects.

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

On macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

When the environment is active, its name may appear at the beginning of the terminal prompt.

### Step 4: Install Required Libraries

Install the packages used by the project:

```bash
pip install pandas numpy matplotlib seaborn streamlit scikit-learn
```

If the application requires any additional packages, install them as well.

## How to Run the Project

### Run the Streamlit Dashboard

Make sure the terminal is open in the project folder and the virtual environment is activated.

Run:

```bash
streamlit run app.py
```

Streamlit will start a local server and display a URL in the terminal. Open the provided local URL in your web browser to use the dashboard.

If the browser does not open automatically, copy the local URL from the terminal and paste it into your browser.

To stop the application, press `Ctrl + C` in the terminal.

### Run the Python Analysis Script

To run the separate analysis script, use:

```bash
python ProjectINT375.py
```

If you are using macOS or Linux, you may need:

```bash
python3 ProjectINT375.py
```

The script may require the dataset path to match your computer. If it uses an old absolute file path, update it to point to `aqi.csv` in the project folder. For example:

```python
pd.read_csv("aqi.csv")
```

## Troubleshooting

**Python is not recognized:** Check that Python is installed and added to PATH. Restart the terminal after installation.

**Streamlit command is not found:** Activate the virtual environment and install Streamlit using:

```bash
pip install streamlit
```

**Dataset file not found:** Confirm that `aqi.csv` is in the project folder and that the filename matches the one used in the code.

**Missing library error:** Install the library named in the error message using `pip install`.

**Application does not start:** Confirm that you are in the correct project folder and run `streamlit run app.py` again.

## Limitations

* The quality of the analysis depends on the datasetâs accuracy and completeness.
* Missing or incorrect values may affect the results.
* The prediction feature provides estimates and may not reflect real-time air quality.
* The project is intended for educational and analytical purposes, not official health or environmental decisions.

## Future Improvements

Possible improvements include adding more recent air quality data, improving data cleaning, comparing additional machine learning models, and adding more interactive filters and visualizations.

## Author
**Shivam Kumar**
GitHub: https://github.com/shivam-kr11


This project was developed as an educational project to practice data analysis, visualization, machine learning, and Streamlit application development.
