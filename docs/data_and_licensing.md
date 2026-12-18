# Data, attribution, and licensing

This note records the dataset and licensing evidence available in the project. It is not legal advice. Dataset images are not included in this repository.

## Repository code

There is no repository-wide `LICENSE` file. No license for reuse, modification, or redistribution of this project's code is granted by this repository. Do not infer a software license from a dataset license or from the presence of source code.

## Original WasteWise dataset

The local `TrashType_Image_Dataset/` contains 2,527 images and is excluded from Git. The project materials inspected for this release do not establish a definitive upstream publisher, image-level rights, or redistribution license. Obtain the data from its authoritative source and independently verify the applicable terms and attribution before using or redistributing it.

## Recyclable Waste Image Dataset v1

- **Creator:** Joao Alves.
- **Record:** [Mendeley Data, version 1](https://data.mendeley.com/datasets/h5pxbsdz4m/1), DOI [10.17632/h5pxbsdz4m.1](https://doi.org/10.17632/h5pxbsdz4m.1).
- **Declared dataset-level license:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Attribution to preserve:** Joao Alves, *Recyclable Waste Image Dataset*, version 1, Mendeley Data, DOI 10.17632/h5pxbsdz4m.1; link to the record and license, and describe any filtering or label review.

The record and archive README declare CC BY 4.0 for the dataset. The archive contained 989 JPEGs although the record/README describe a 1,000-image subset. The available materials do not provide per-image photographer attribution, file-level rights exceptions, or evidence of privacy/model releases. A dataset-level declaration does not independently establish each image's rights. Accordingly, the image-level rights caveat remains unresolved; do not redistribute these images based solely on the dataset-level declaration. Supplemental labels in the V2 experiment are provisional.

## External RealWaste sample

The limited external evaluation used a 120-image sample sourced from [the Hugging Face RealWaste dataset repository](https://huggingface.co/datasets/shahzaibvohra/realwaste), pinned in the local attribution record to revision `c626504f80c98ffe0d437e8ebf65a642e8d9fdba`. The underlying dataset citation recorded locally is:

> Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G

The local attribution record identifies CC BY 4.0. The sample and source images are excluded from this repository. The mapping of RealWaste `Miscellaneous Trash` to WasteWise `trash` is an evaluation crosswalk, not proof that the class definitions are equivalent.

## Before publishing additional data

1. Keep image collections, archives, per-image audit exports, and model checkpoints out of Git unless redistribution rights and attribution have been independently confirmed.
2. Verify upstream licenses and any image-specific notices; preserve attribution and change notices.
3. Keep private filesystem paths, local user names, and per-image prediction records out of public reports.
4. Do not describe model or dataset weights as freely redistributable unless their terms have been checked separately.
