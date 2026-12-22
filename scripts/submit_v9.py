"""Submit the v9 kernel (novartis-notebook-v9) to the code competition."""
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
resp = api.competition_submit_code(
    file_name="submission.csv",
    message="v9: +leader Compact_IPCW_P head (IPCW horizons + pair on compact clinical)",
    competition="novartis-breastcancer",
    kernel="sanyaoluameye/novartis-notebook-v9",
    kernel_version=1,
)
print(resp)
