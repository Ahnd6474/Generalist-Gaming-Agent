---
license: mit
dataset_info:
  features:
  - name: filename
    dtype: string
  - name: youtube_id
    dtype: string
  - name: duration
    dtype: float64
  - name: start_time
    dtype: float64
  - name: end_time
    dtype: float64
  - name: youtube_link
    dtype: string
  - name: json_content_str
    dtype: string
  splits:
  - name: train
    num_bytes: 2395536023
    num_examples: 144840
  - name: bad_jsons
    num_bytes: 751071583
    num_examples: 33913
  download_size: 1085414432
  dataset_size: 3146607606
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: bad_jsons
    path: data/bad_jsons-*
language:
- en
tags:
- Games
- Video Games
pretty_name: Gameplay Walkthrough QA
size_categories:
- 100K<n<1M
---