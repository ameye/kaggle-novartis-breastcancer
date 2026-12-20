"""Submit the v6 kernel (novartis-notebook-v6) to the code competition."""
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
resp = api.competition_submit_code(
    file_name="submission.csv",
    message="v6: +compact clinical-panel (P5 Coxnet) 6th member",
    competition="novartis-breastcancer",
    kernel="sanyaoluameye/novartis-notebook-v6",
    kernel_version=1,
)
print(resp)
