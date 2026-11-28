"""Independent train/dev roots for the pinned official G0.5 SO dataset.

Use only with GalaxeaVLA 89f2322b4ad016e192437adc1a2c253b05bab246.
No model is defined here; all image slots and sample transforms remain upstream.
"""
from pathlib import Path
import json

from g05.data.so100_canonical_dataset import SO100CanonicalLerobotDatasetV3


class CourseSO101Dataset(SO100CanonicalLerobotDatasetV3):
    def __init__(self, dataset_dirs, course_dev_dirs, is_training_set=False,
                 val_set_proportion=0.0, **kwargs):
        train = [str(Path(p).resolve()) for p in dataset_dirs]
        dev = [str(Path(p).resolve()) for p in course_dev_dirs]
        if not train or not dev or set(train) & set(dev):
            raise ValueError("Provide separate nonempty training/development dataset roots")
        if val_set_proportion != 0.0:
            raise ValueError("Disable the upstream automatic episode split; explicit roots already define membership")
        selected = train if is_training_set else dev
        for root in selected:
            path = Path(root) / "course-provenance.json"
            if not path.is_file():
                raise ValueError("Use the verified model-frame conversion output")
            provenance = json.loads(path.read_text(encoding="utf-8"))
            if provenance.get("coordinate_convention") != "official_g05_so100_model_frame" or provenance.get("contract", {}).get("revision") != "89f2322b4ad016e192437adc1a2c253b05bab246":
                raise ValueError("Converted data do not declare the fixed official model-frame contract")
        super().__init__(dataset_dirs=selected, is_training_set=is_training_set,
                         val_set_proportion=0.0, **kwargs)
