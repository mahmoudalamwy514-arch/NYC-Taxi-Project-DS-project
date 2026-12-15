# NYC Taxi Trip Duration Prediction

This project uses trip coordinates and pickup-time information to estimate the duration of an NYC taxi trip. It includes data cleaning, feature engineering, a Random Forest regression model, and a Streamlit interface.

## Project workflow

1. Clean the trip records and remove invalid or incomplete rows.
2. Calculate straight-line distance between pickup and drop-off coordinates using the Haversine formula.
3. Extract pickup hour and day of week.
4. Select features and train a Random Forest Regressor.
5. Evaluate the model with MAE, RMSE, and R².
6. Use the saved model in a Streamlit app.

## Features used by the app

The current app passes these four features to the saved model, in this order:

1. Haversine distance in kilometres
2. Passenger count
3. Pickup hour
4. Pickup weekday (Monday = 0, Sunday = 6)

The target in the original NYC Taxi Trip Duration dataset is recorded in seconds. The app converts the model output to minutes for display.

## Repository structure

```text
NYC-Taxi-Project-DS-project/
├── app/streamlit_app.py
├── model/model.pkl
├── notebooks/EDA.ipynb
├── src/
│   ├── cleaning.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── imbalance.py
│   └── model.py
└── requirements.txt
```

## Setup

Use Python 3.10 or newer:

```bash
git clone https://github.com/mahmoudalamwy514-arch/NYC-Taxi-Project-DS-project.git
cd NYC-Taxi-Project-DS-project
python -m venv .venv
```

Activate the environment and install the dependencies:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the app

The repository includes a serialized model at `model/model.pkl`. Start the interface from the repository root:

```bash
streamlit run app/streamlit_app.py
```

Enter pickup and drop-off coordinates, passenger count, hour, and weekday. The map displays the two points; the Haversine distance is a straight-line distance, not a road-route distance.

## Price display

The application also displays an illustrative price estimate calculated from fixed values in the app. This amount is **not** produced by a trained fare model and should not be treated as a real taxi quote.

## Evaluation and limitations

The evaluation module reports MAE, RMSE, and R² when called with a trained model and test set. The app depends on the feature order and preprocessing used when the saved model was trained. The model is an educational project and should not be used for operational trip planning or pricing.
