"""Submit the v7 kernel (novartis-notebook-v7) to the code competition."""
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
resp = api.competition_submit_code(
    file_name="submission.csv",
    message="v7: +biological feature-set CatBoost-AFT 7th member",
    competition="novartis-breastcancer",
    kernel="sanyaoluameye/novartis-notebook-v7",
    kernel_version=1,
)
print(resp)
