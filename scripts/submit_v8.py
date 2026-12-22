"""Submit the v8 kernel (novartis-notebook-v8) to the code competition."""
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
resp = api.competition_submit_code(
    file_name="submission.csv",
    message="v8: +pairwise-logit ranker 8th member",
    competition="novartis-breastcancer",
    kernel="sanyaoluameye/novartis-notebook-v8",
    kernel_version=1,
)
print(resp)
