# Data Collection Documentation

## Sources recorded in the dataset

The combined raw dataset is `data/raw/all_youtube_comments.csv`.

| Source | Collection platform | Comments |
|---|---|---:|
| Fana Television | YouTube | 500 |
| Fana Entertainment | YouTube | 143 |
| EBC | YouTube | 129 |

The data has a `comment_id`, `comment_text`, `date`, `source`, `platform`, and `post_id` field.

## Collection method

Comments were collected from public YouTube channel videos using the YouTube Data API. Collection code and API setup are in `notebooks/01_data_collection.ipynb` and the raw CSV is retained in `data/raw/`.

## Collection period

The dataset records comment publication dates in ISO-8601 format. A project-wide collection-period summary should be regenerated from `all_youtube_comments.csv` before final submission.

## Privacy and terms

Only public comment text and platform metadata were collected. Private messages and unnecessary personal data were not requested. Collection should remain within YouTube's API quotas and terms of service.

## Compliance gaps

The current combined dataset has 772 rows before cleaning and is below the assignment's minimum of 5,000 comments. It also uses only YouTube sources even though at least three different sources or channels is met by the recorded channel/source values. Additional channels or sources and a larger collection are required before final submission.

Before final submission, add a collection log containing the exact channel URLs, API query parameters, collection start/end time, and video/post IDs.
