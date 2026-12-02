import numpy as np
import pandas as pd
import pickle, os, warnings, argparse

from xgboost import XGBRegressor  # noqa: F401  (required to unpickle the models)

# Command Line Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model_type', default='complex', help='complex or compact')
parser.add_argument('--data_csv', default='src/sample_data.csv', help='Path to the patient data CSV file')
parser.add_argument('--output_dir', default='output', help='Directory to save the output CSV files')
parser.add_argument('--calibration', default='recalibrated', choices=['recalibrated', 'original'],
                    help='recalibrated (default): slope-recalibrated relative hazard and baseline; original: uncalibrated model output')
args = parser.parse_args()

IS_COMPLEX = (args.model_type.lower() == 'complex')
MODEL_SUFFIX = 'complex' if IS_COMPLEX else 'compact'
RECALIBRATE = (args.calibration == 'recalibrated')
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
DATA_CSV = args.data_csv
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Library Setup
warnings.filterwarnings("ignore")
pd.set_option('display.max_columns', None)

# Column Names (the order must not be changed: the models were trained on arrays in this order)
DEMO_FEATURES       = ['AGE', 'SEX', 'BMI', 'KPS', 'CHARLSON']
CANCER_FEATURES     = ['CANCER_TYPE', 'T_STAGE', 'N_STAGE', 'M_STAGE', 'CANCER_STAGE']
MOLECULAR_FEATURES  = ['ER', 'PR', 'HER2', 'KI67_HIGH', 'SUV_MAX']
OP_FEATURES         = ['NEOADJ_RT', 'NEOADJ_CT', 'OP_RESECTION']
THERAPY_FEATURES    = ['CTX', 'HORMONE_TX', 'ANTI_HER2_TX', 'RT']
RESPONSE_FEATURES   = ['RECIST']

INP_FEATURES = DEMO_FEATURES + CANCER_FEATURES + MOLECULAR_FEATURES
if IS_COMPLEX:
    INP_FEATURES += OP_FEATURES + THERAPY_FEATURES + RESPONSE_FEATURES

# Categorical Mappings
SEX_MAP = {'M': 0, 'F': 1}
CANCER_TYPE_MAP = {
    'IDC': 0, 'DC': 0, 'DUCTAL': 0, 'INVASIVE DUCTAL CARCINOMA': 0,
    'ILC': 1, 'LC': 1, 'LOBULAR': 1, 'INVASIVE LOBULAR CARCINOMA': 1,
}  # all other histologies -> 2 (other)
T_STAGE_MAP = {'TIS': 0, 'IS': 0, 'T1': 1, 'T2': 2, 'T3': 3, 'T4': 4}
N_STAGE_MAP = {'N0': 0, 'N1': 1, 'N2': 2, 'N3': 3}
M_STAGE_MAP = {'M0': 0, 'M1': 1}
CANCER_STAGE_MAP = {
    '0': 0, 'IA': 1, 'IB': 2, 'IIA': 3, 'IIB': 4,
    'IIIA': 5, 'IIIB': 6, 'IIIC': 7, 'IV': 8
}
RECIST_MAP = {'CR': 0, 'PR': 1, 'SD': 2, 'PD': 3}

def _map(series, mapping, default=None):
    """Map string categories (case-insensitive); keep numeric codes as they are; blanks -> NaN."""
    def f(x):
        if pd.isna(x) or str(x).strip() == '':
            return np.nan
        s = str(x).strip().upper()
        if s in mapping:
            return mapping[s]
        try:
            return float(s)
        except ValueError:
            if default is not None:
                return default
            raise ValueError(f'Unknown category: {x}')
    return series.apply(f)

# Load Data and Preprocess
def load_data(filename):
    df = pd.read_csv(filename, encoding='utf-8')
    df['SEX']           = _map(df['SEX'], SEX_MAP)
    df['CANCER_TYPE']   = _map(df['CANCER_TYPE'], CANCER_TYPE_MAP, default=2)
    df['T_STAGE']       = _map(df['T_STAGE'], T_STAGE_MAP)
    df['N_STAGE']       = _map(df['N_STAGE'], N_STAGE_MAP)
    df['M_STAGE']       = _map(df['M_STAGE'], M_STAGE_MAP)
    df['CANCER_STAGE']  = _map(df['CANCER_STAGE'], CANCER_STAGE_MAP)
    if 'RECIST' in df.columns:
        df['RECIST']    = _map(df['RECIST'], RECIST_MAP)
    return df

# Load Model and Make Inference
def load_model_dict(suffix=MODEL_SUFFIX):
    return pickle.load(open(os.path.join(SRC_DIR, f'model_{suffix}.pth'), 'rb'))

def run_model(X, model_dict):
    """Each XGBoost regressor (objective='survival:cox') returns a relative hazard, exp(f(x)).
    The five fold models are averaged on the relative-hazard scale."""
    y_pred_list = [model_dict[fold].predict(X) for fold in range(len(model_dict))]
    return np.mean(y_pred_list, axis=0)

# Recalibration: HR* = exp(beta * (log HR - mean log HR of the development set))
def recalibrate(hr_score, suffix=MODEL_SUFFIX):
    p = pd.read_csv(os.path.join(SRC_DIR, 'recalibration_params.csv')).set_index('model').loc[suffix]
    return np.exp(p['beta'] * (np.log(hr_score) - p['lp_mean_tval']))

# Load Baseline Cumulative Hazard
def load_baseline_cumulative_hazard(suffix=MODEL_SUFFIX, recalibrated=RECALIBRATE):
    filename = f'baseline_cumulative_hazard_{suffix}.csv' if recalibrated else f'baseline_cumulative_hazard_{suffix}_original.csv'
    return pd.read_csv(os.path.join(SRC_DIR, filename), encoding='utf-8')

# Full Pipeline
if __name__ == '__main__':
    df = load_data(filename=DATA_CSV)
    X = df[INP_FEATURES].astype(float).values
    pid_list = df['PID'].astype(str).tolist()
    model_dict = load_model_dict()
    hr_score_list = run_model(X, model_dict)                       # HR score (model output)
    rh_pred_list = recalibrate(hr_score_list) if RECALIBRATE else hr_score_list

    df_base_hz = load_baseline_cumulative_hazard()

    summary_rows = []
    for pid, hr_score, rh_pred in zip(pid_list, hr_score_list, rh_pred_list):
        df_hz = df_base_hz.copy()

        df_hz['H_median'] = df_hz['H0_median'] * rh_pred
        df_hz['H_lower']  = df_hz['H0_lower']  * rh_pred
        df_hz['H_upper']  = df_hz['H0_upper']  * rh_pred

        df_hz['S_median'] = np.exp(-df_hz['H_median'])
        df_hz['S_lower']  = np.exp(-df_hz['H_upper'])
        df_hz['S_upper']  = np.exp(-df_hz['H_lower'])

        df_hz.drop(columns=['H0_median', 'H0_lower', 'H0_upper'], inplace=True)
        df_hz.to_csv(os.path.join(OUTPUT_DIR, f'{pid}.csv'), index=False)

        s = df_hz.set_index('time')['S_median']
        summary_rows.append({'PID': pid, 'model': MODEL_SUFFIX, 'calibration': args.calibration,
                             'hr_score': hr_score, 'relative_hazard': rh_pred,
                             **{f'risk_{t}m': 1 - s.loc[t] for t in [12, 24, 36, 60]}})

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(OUTPUT_DIR, 'summary.csv'), index=False)
    print(df_summary.round(4).to_string(index=False))
