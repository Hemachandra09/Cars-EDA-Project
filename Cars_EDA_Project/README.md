# Exploratory Data Analysis on a Cars Dataset

A beginner-friendly Python project that cleans, explores and visualises a used-car dataset
from CarDekho (India) and automatically writes a PDF report.
No machine learning is used - this is only Exploratory Data Analysis (EDA).

**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, ReportLab

---

## What the project does

Running one file (`cars_eda_project.py`) does everything:

1. Loads `data/cars.csv`
2. Shows first/last 5 rows, shape, column names and data types
3. Separates numerical and categorical columns
4. Checks missing values, duplicate rows and inconsistent labels
5. Cleans the data and explains every decision (for example it converts `"1248 CC"`,
   `"74 bhp"`, `"23.4 kmpl"` and torque texts into real numbers)
6. Shows the dataset size before and after cleaning
7. Calculates descriptive statistics
8. Performs univariate, bivariate and multivariate analysis, finds outliers, calculates correlations
9. Saves 11 charts in `output/charts/`
10. Prints 10 insights - every number is calculated from the data, nothing is typed by hand
11. Builds the PDF report `output/Cars_EDA_Report.pdf` (8 pages)

## Dataset

| Item | Detail |
|---|---|
| Content | Used-car listings from CarDekho.com (India) |
| File | `data/cars.csv` (8,128 rows, 13 columns) |
| Columns | name, year, selling_price, km_driven, fuel, seller_type, transmission, owner, mileage, engine, max_power, torque, seats |
| Public source | Kaggle: "Vehicle dataset from CarDekho" (Kaggle user: nehalbirla) |

Prices are in Indian rupees (INR). Charts show them in lakh (1 lakh = 100,000 INR).
The licence of the dataset was not checked, which is why `data/cars.csv` is listed in
`.gitignore` (it will not be uploaded to GitHub unless you remove that line).

## Folder structure

```
Cars_EDA_Project/
    cars_eda_project.py      <- the only code file (all analysis is here)
    README.md
    requirements.txt         <- list of libraries to install
    .gitignore
    data/
        cars.csv             <- the dataset
    output/
        Cars_EDA_Report.pdf  <- generated report
        cars_cleaned.csv     <- cleaned dataset (generated)
        chart_observations.txt   <- observation for every chart (generated)
        charts/              <- 11 PNG charts (generated)
```

---

## How to run it (complete beginner guide)

### Step 1 - Download and extract the project
1. Download `Cars_EDA_Project.zip`.
2. Right-click the ZIP file and choose **Extract All...** (Windows) or double-click it (Mac).
3. Move the extracted `Cars_EDA_Project` folder somewhere easy, for example your Desktop.

### Step 2 - Install Python (skip if you already have it)
1. Check first. Open a terminal (Windows: press the Windows key, type `cmd`, press Enter) and run:
   ```
   python --version
   ```
   If it shows `Python 3.9` or higher, go to Step 3. (On Mac/Linux use `python3 --version`.)
2. Otherwise download Python from <https://www.python.org/downloads/> and run the installer.
   **On Windows, tick the box "Add python.exe to PATH" on the first screen**, then click Install Now.
3. Close and reopen the terminal and check `python --version` again.

### Step 3 - Install VS Code and open the project
1. Install VS Code from <https://code.visualstudio.com/>.
2. Open VS Code, then choose **File > Open Folder...** and select the `Cars_EDA_Project` folder.
   (You must open the folder, not just one file.)
3. When VS Code suggests installing the **Python extension**, click Install.
4. Open the terminal inside VS Code: menu **Terminal > New Terminal**.
   The terminal opens already inside your project folder.

### Step 4 - (Recommended) create a virtual environment
A virtual environment keeps this project's libraries separate from the rest of your computer.

**Windows (PowerShell or Command Prompt):**
```
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux:**
```
python3 -m venv venv
source venv/bin/activate
```
You will see `(venv)` at the start of the terminal line. If VS Code asks whether to use the
new environment, click **Yes**.

> Windows PowerShell may say "running scripts is disabled". Run this once, then activate again:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
> (or simply use the Command Prompt instead of PowerShell).

### Step 5 - Install the required libraries
```
pip install -r requirements.txt
```
This installs pandas, numpy, matplotlib, seaborn and reportlab. It can take a few minutes.

### Step 6 - Run the project (this also creates the PDF)
```
python cars_eda_project.py
```
(Mac/Linux: `python3 cars_eda_project.py`)

The script prints each step in the terminal. It usually takes under a minute. At the end you will see
`DONE`.

### Step 7 - Open the results
- **PDF report:** `output/Cars_EDA_Report.pdf` (generated automatically by the same command - there is no separate step)
- **Charts:** `output/charts/`
- **Chart observations:** `output/chart_observations.txt`

In VS Code, click the file in the left panel to open it, or double-click it in your file explorer.

### Step 8 - Put your name on the report
Open `cars_eda_project.py` and near the top change these two lines:
```python
STUDENT_NAME = "Your Name Here"
BATCH = "Your Batch Here"
```
Save the file and run the project again. The PDF cover page will show your name and batch.

> The assignment recommends the file name `StudentName_Cars_EDA_Project.py`. You can rename the
> file - it still works. Keep the `data/cars.csv` file in a `data` folder next to it.

---

## Fixing common errors

| Error message | What it means | Fix |
|---|---|---|
| `'python' is not recognized...` | Python is not installed or not on PATH | Reinstall Python and tick "Add python.exe to PATH". On Mac/Linux use `python3`. |
| `ModuleNotFoundError: No module named 'pandas'` (or seaborn, reportlab...) | Libraries not installed, or the virtual environment is not active | Activate the environment (Step 4) and run `pip install -r requirements.txt` |
| `'pip' is not recognized` | pip is not on PATH | Use `python -m pip install -r requirements.txt` |
| `ERROR: dataset not found` | `cars.csv` is missing or in the wrong folder | Put it at `Cars_EDA_Project/data/cars.csv` |
| `PermissionError ... Cars_EDA_Report.pdf` | The PDF is open in another program | Close the PDF viewer and run again |
| `running scripts is disabled on this system` | PowerShell security setting | See the note in Step 4 or use Command Prompt |
| Script runs but you cannot find the PDF | You opened a different folder in VS Code | Look in `output/` inside the folder that contains `cars_eda_project.py` |
| Charts look different in the PDF | Nothing is wrong | The PDF uses the 8 required charts; all 11 are in `output/charts/` |

If you get an error not listed here, copy the **last 5-10 lines** of the terminal output and search them
online or ask your mentor.

---

## How to upload the project to GitHub

**One-time setup**
1. Create a free account at <https://github.com>.
2. Install Git from <https://git-scm.com/downloads> (accept the default options).
3. Tell Git who you are (use your own name and email):
   ```
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```

**Create the repository**
1. On GitHub click **+ > New repository**.
2. Name it `Cars_EDA_Project`, leave it empty (do **not** tick "Add a README"), click **Create repository**.

**Upload from VS Code terminal** (run these in the project folder, one line at a time):
```
git init
git add .
git commit -m "Cars EDA project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Cars_EDA_Project.git
git push -u origin main
```
Replace `YOUR-USERNAME` with your GitHub user name. GitHub may open a browser window asking you to sign in.

Because of `.gitignore`, the `venv` folder and `data/cars.csv` are not uploaded. Anyone who downloads
your repository must place the dataset in `data/cars.csv` before running.

**Later changes:**
```
git add .
git commit -m "Describe what you changed"
git push
```

---

## Cleaning decisions in short

| Problem found | What was done and why |
|---|---|
| Mileage, engine, max_power, torque stored as text with units | Converted to numbers (`mileage_kmpl`, `engine_cc`, `max_power_bhp`, `torque_nm`); text cannot be averaged or correlated |
| 88 mileage values in km/kg (CNG/LPG cars) | Set to missing - km/kg and kmpl are different units |
| Torque in both Nm and kgm | Converted kgm to Nm (1 kgm = 9.80665 Nm); values without a unit set to missing |
| 0 bhp / 0 CC / 0 kmpl values | Set to missing - zero is not a real measurement |
| About 3% of cars missing engine/power/torque/mileage/seats | Kept as missing, not guessed |
| km_driven of 1,500,000 and 2,360,457 | Removed 2 rows - unrealistic odometer readings |
| 1,202 exact duplicate rows | Removed (no listing ID exists, so identical rows would count one car twice) |
| No brand column | Brand created from the first word of the name; "Land" fixed to "Land Rover", "Ashok" to "Ashok Leyland" |
| High prices and high power cars (outliers) | Kept - they are real cars |

## Limitations
Asking prices (not final sale prices), one website, one country, unknown collection date,
no city/body type/condition, tiny categories (CNG, LPG, Test Drive Car), and correlations do not prove
cause and effect. The PDF report lists all limitations in detail.

## Academic note
Be ready to explain every step to your mentor. Read the code comments from top to bottom - each
step is in its own clearly labelled section (STEP 1 to STEP 8).
