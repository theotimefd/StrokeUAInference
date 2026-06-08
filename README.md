# BrainUAInference

## Description
BrainUAInference generates unsupervised anomaly detection maps from brain ADC and T2 FLAIR MRI nifti files.
This was built with stroke lesions in mind, but since it is unsupervised it can be used to detect any abnormality. At the core two DDPM models are used, trained on both ADC and FLAIR healthy brains.

## Table of Contents
- [Installation](#installation)
- [Usage](#usage)
- [Config File Description](#config-file-description)
- [License](#license)
- [Author](#author)

## Installation
Specify the requirements and the steps to install the project.
```bash
git clone https://github.com/theotime/StrokeUAInference.git
cd StrokeUAInference
# Install dependencies
# Use python 3.12
python3.12 -m venv strokeuaenv
source strokeuaenv/bin/activate
pip install -r requirements.txt
```

## Usage
Provide examples and instructions on how to use the project.
Settings are specified inside the config.json file.
```bash
python strokeuainference -c config.json
```

## Config File Description
- `input_folder`: the folder with nifti files to process
- `output_folder`: the folder where the output files will be saved
- `sequence`: input MRI type. either 'ADC' or 'FLAIR' 
- `save_segmentation_masks`: true if a threshold should be applied to the anomaly map, resulting in an additional segmentation nifti file.
- `segmentation_threshold`: the theshold used to turn the anomaly map into a binary segmentation map
- `already_preprocessed`: true if the input nifti files have already been skullstriped registered to a 128x128x128 MNI template. If false: the files will be skullstriped using hd-bet and registered to a 128x128x128 MNI template
- `save_preprocessed_image`: true if the preprocessing step should be saved
- `use_post_processing`: true if a median filter should be apply to smooth the anomaly maps (the post-processed anomaly map will be saved). If save_segmentation_masks is true, additional post-processing (erosion-dilation and binary fill holes) steps will be applied to the segmentation mask and be saved.
- `nb_inference`: number of averaged inference for the anomaly maps
- `post_processing`: post processing parameters used if use_post_processing = true


## License
State the license under which the project is distributed.

Uses HD-BET for skullstripping MRI preprocessing
https://github.com/MIC-DKFZ/hd-bet 

## Author
* **Theotime Fehr Delude** - [GitHub Profile](https://github.com/theotimefd)